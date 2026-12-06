// MITER_EXP_UGAIN=pq: the pooled-noise model (core/exp_noise.hpp) and the EBCAT pieces it feeds
// (per-leaf noise in the DerSimonian-Laird estimate, posterior variance of a shrunken sum).
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

#include "core/categorical.hpp"
#include "core/exp_noise.hpp"
#include "core/histogram.hpp"

namespace en = miter::exp_noise;

TEST(ExpNoise, PolygammaValues) {
    constexpr double kEuler = 0.57721566490153286;
    constexpr double kPi = 3.14159265358979324;
    EXPECT_NEAR(en::digamma(1.0), -kEuler, 1e-12);
    EXPECT_NEAR(en::digamma(0.5), -kEuler - 2.0 * std::log(2.0), 1e-12);
    EXPECT_NEAR(en::trigamma(1.0), kPi * kPi / 6.0, 1e-12);
    EXPECT_NEAR(en::trigamma(0.5), kPi * kPi / 2.0, 1e-11);
    EXPECT_NEAR(en::tetragamma(1.0), -2.4041138063191886, 1e-11); // -2 zeta(3)
    for (const double x : {0.05, 0.3, 1.0, 5.0, 100.0, 1e5}) {
        EXPECT_NEAR(en::trigamma_inverse(en::trigamma(x)) / x, 1.0, 1e-7) << x;
    }
}

TEST(ExpNoise, SmythFitSelfGates) {
    // Equal variances: the log-variance spread is pure sampling spread, d0 = inf, every node
    // gets s0^2 (close to the common variance).
    std::vector<double> s2(16, 2.0);
    std::vector<double> d(16, 30.0);
    const auto eq = en::smyth_fit(s2.size(), s2.data(), d.data());
    EXPECT_TRUE(std::isinf(eq.d0));
    EXPECT_NEAR(eq.s02, 2.0, 0.1);
    // Spread far beyond sampling: finite d0, posterior between s0^2 and the node's own.
    for (std::size_t j = 0; j < s2.size(); ++j) {
        s2[j] = (j % 2 == 0) ? 0.2 : 20.0;
    }
    const auto het = en::smyth_fit(s2.size(), s2.data(), d.data());
    ASSERT_TRUE(std::isfinite(het.d0));
    EXPECT_GT(het.d0, 0.0);
    const double post = en::moderate(het, 20.0, 30.0);
    EXPECT_GT(post, het.s02);
    EXPECT_LT(post, 20.0);
    // One usable group (others with d = 0): d0 = inf, s0^2 from that group.
    const double s1[3] = {4.0, 0.0, 7.0};
    const double d1[3] = {10.0, 0.0, 0.0};
    const auto one = en::smyth_fit(3, s1, d1);
    EXPECT_TRUE(std::isinf(one.d0));
    EXPECT_NEAR(one.s02, 4.0, 0.5);
    const auto none = en::smyth_fit(0, nullptr, nullptr);
    EXPECT_EQ(none.s02, 0.0);
}

TEST(ExpNoise, ChildQ) {
    // One row, or d0 = inf: the parent's noise times H.
    EXPECT_DOUBLE_EQ(en::child_q(2.0, 5.0, 40.0, 1.0, 1.0, 1600.0), 2.0);
    EXPECT_DOUBLE_EQ(en::child_q(2.0, std::numeric_limits<double>::infinity(), 3.0, 4.0, 4.0, 9.0),
                     8.0);
    // n = 4 unit-hessian rows g = 1, 2, 3, 6: S = 50 - 144 / 4 = 14; d0 = 6, phi_p = 2:
    // phi = (6 * 2 + 14) / (6 + 3) = 26 / 9, Q = 4 * 26 / 9.
    EXPECT_NEAR(en::child_q(2.0, 6.0, 12.0, 4.0, 4.0, 50.0), 4.0 * 26.0 / 9.0, 1e-12);
    EXPECT_EQ(en::child_q(2.0, 6.0, 0.0, 0.0, 3.0, 0.0), 0.0);
    // Extreme-but-real leaf: 1 row with g = 40, parent noise 1: own Q = 1600 = G^2 (UGAIN sees
    // no signal), pooled Q = 1.
    EXPECT_LT(en::child_q(1.0, 3.0, 40.0, 1.0, 1.0, 1600.0), 1600.0 / 100.0);
}

TEST(ExpNoise, FitLevel) {
    // Two leaves of unit-hessian rows: n = 11, S = 10 (s^2 = 11 * 10 / (10 * 11) = 1) and
    // n = 1 (no df: posterior = s0^2).
    const double cnt[2] = {11.0, 1.0};
    const double G[2] = {0.0, 5.0};
    const double H[2] = {11.0, 1.0};
    const double Q[2] = {10.0, 25.0};
    double phi[2] = {};
    const auto fit = en::fit_level(2U, cnt, G, H, Q, phi);
    EXPECT_TRUE(std::isinf(fit.d0));
    EXPECT_DOUBLE_EQ(phi[0], fit.s02);
    EXPECT_DOUBLE_EQ(phi[1], fit.s02);
    EXPECT_NEAR(fit.s02, 1.0, 0.15);
}

TEST(ExpNoise, EbcatPerLeafNoiseAndPosteriorVariance) {
    // Two leaves, 6 bins each. Equal per-leaf v equals the scalar-v estimate.
    std::vector<miter::HistBin> hist(12);
    const double means[6] = {0.3, -0.3, 0.1, -0.1, 0.2, -0.2};
    for (std::size_t l = 0; l < 2; ++l) {
        for (std::size_t b = 0; b < 6; ++b) {
            hist[l * 6 + b] = {40.0 * means[b] * (l == 0 ? 1.0 : 0.5), 20.0, 20};
        }
    }
    double m[2] = {};
    const double vv[2] = {1.0, 1.0};
    const double t_scalar = miter::ebcat_tau2(hist.data(), 2U, 6U, 6U, nullptr, 1.0, m);
    const double t_leaf = miter::ebcat_tau2(hist.data(), 2U, 6U, 6U, nullptr, 1.0, m, vv);
    EXPECT_NEAR(t_leaf, t_scalar, 1e-14);
    EXPECT_GT(t_scalar, 0.0);
    // A noisier second leaf counts less: its spread is divided by its larger v.
    const double vh[2] = {1.0, 4.0};
    EXPECT_GE(miter::ebcat_tau2(hist.data(), 2U, 6U, 6U, nullptr, 1.0, m, vh), 0.0);
    const double vz[2] = {0.0, 0.0}; // no noise estimate: no evidence
    EXPECT_EQ(miter::ebcat_tau2(hist.data(), 2U, 6U, 6U, nullptr, 1.0, m, vz), 0.0);
    // Posterior variance v h B: B -> 1 gives v h, B = 0 gives 0.
    EXPECT_NEAR(miter::ebcat_post_var(20.0, 1e12, 2.0), 40.0, 1e-9);
    EXPECT_EQ(miter::ebcat_post_var(20.0, 0.0, 2.0), 0.0);
    EXPECT_NEAR(miter::ebcat_post_var(20.0, 0.1, 2.0), 2.0 * 20.0 * (2.0 / 4.0), 1e-12);
    EXPECT_EQ(miter::ebcat_post_var(0.0, 0.1, 2.0), 0.0);
}
