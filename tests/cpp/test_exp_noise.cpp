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

// MITER_EXP_SMALLH: the secant information H~ = H x / log(1 + x), x = R |G| / H.
TEST(ExpNoise, SecantInformation) {
    // R = 0 (squared loss), G = 0 or H <= 0: H back, bit for bit.
    EXPECT_EQ(en::sec_h(3.7, 1.25, 0.0), 1.25);
    EXPECT_EQ(en::sec_h(0.0, 1.25, 1.0), 1.25);
    EXPECT_EQ(en::sec_h(2.0, 0.0, 1.0), 0.0);
    // Small steps: Newton (H~ = H (1 + x / 2 + O(x^2))).
    EXPECT_NEAR(en::sec_h(1e-4, 1.0, 1.0), 1.0 + 0.5e-4, 1e-9);
    // H <= H~ <= H + R |G| / 2, and degree-1 homogeneous (weights scale G and H alike).
    for (const double g : {-50.0, -3.0, -0.2, 0.7, 4.0, 900.0}) {
        for (const double h : {1e-12, 1e-3, 0.4, 2.0, 30.0}) {
            for (const double r : {0.5, 1.0}) {
                const double s = en::sec_h(g, h, r);
                EXPECT_GE(s, h);
                EXPECT_LE(s, h + 0.5 * r * std::fabs(g) * (1.0 + 1e-12));
                EXPECT_NEAR(en::sec_h(1000.0 * g, 1000.0 * h, r) / (1000.0 * s), 1.0, 1e-12);
            }
        }
    }
    // The step -G / H~ is the self-concordant trust-region step sign(-G) log(1 + R |G| / H) / R.
    EXPECT_NEAR(3.0 / en::sec_h(-3.0, 0.012, 1.0), std::log1p(3.0 / 0.012), 1e-12);
    EXPECT_NEAR(3.0 / en::sec_h(-3.0, 0.012, 0.5), 2.0 * std::log1p(0.5 * 3.0 / 0.012), 1e-12);
    // The pc2 leaf (3 rows at p = 0.004, all positive): Newton +250 logits, secant step +5.5,
    // information about 0.54 (the 3 rows near p = 1/2 carry 0.75) instead of 0.012.
    const double p = 0.004;
    const double G = 3.0 * (p - 1.0);
    const double H = 3.0 * p * (1.0 - p);
    EXPECT_NEAR(-G / H, 250.0, 1e-9);
    EXPECT_LT(-G / en::sec_h(G, H, 1.0), 5.6);
    EXPECT_GT(en::sec_h(G, H, 1.0), 0.5);
    // H so small that R |G| / H overflows: finite, |step| = log(DBL_MAX) / R.
    const double s_tiny = en::sec_h(1.0, 1e-310, 1.0);
    EXPECT_TRUE(std::isfinite(s_tiny));
    EXPECT_NEAR(1.0 / s_tiny, std::log(std::numeric_limits<double>::max()), 1e-9);
}

// SMALLH in the Smyth input: a leaf of confidently wrong rows no longer has a near-infinite
// variance per unit hessian.
TEST(ExpNoise, SecantNodeVariance) {
    // 3 rows at p = 0.004 with y = 1 plus 97 rows at p = 0.004 with y = 0.
    const double p = 0.004;
    const double n = 100.0;
    const double G = 3.0 * (p - 1.0) + 97.0 * p;
    const double H = n * p * (1.0 - p);
    const double Q = 3.0 * (1.0 - p) * (1.0 - p) + 97.0 * p * p;
    double s2_plain = 0.0;
    double d_plain = 0.0;
    double s2_sec = 0.0;
    double d_sec = 0.0;
    en::node_var(n, G, H, Q, s2_plain, d_plain);
    en::node_var(n, G, H, Q, s2_sec, d_sec, 1.0);
    EXPECT_EQ(d_plain, d_sec);
    EXPECT_GT(s2_plain, 6.0); // ~7: the stale p says the rows are 7x noisier than log loss allows
    EXPECT_LT(s2_sec, 0.5 * s2_plain);
    double s2_r0 = 0.0;
    double d_r0 = 0.0;
    en::node_var(n, G, H, Q, s2_r0, d_r0, 0.0);
    EXPECT_EQ(s2_r0, s2_plain);
}

// SMALLH in EBCAT: one bin of confidently wrong rows made DerSimonian-Laird's tau^2 explode
// (sum (g - h m)^2 / h ~ 1 / h); with each bin's secant information it is about 80x smaller.
TEST(ExpNoise, SecantEbcatTau2) {
    std::vector<miter::HistBin> bins(8);
    for (std::size_t b = 0; b < 7; ++b) { // 7 ordinary bins of 30 rows near p = 0.3
        bins[b].c = 30;
        bins[b].h = 30.0 * 0.21;
        bins[b].g = (b % 2 == 0) ? 0.6 : -0.6;
    }
    bins[7].c = 3; // 3 rows at p = 0.004, all positive
    bins[7].h = 3.0 * 0.004 * 0.996;
    bins[7].g = 3.0 * (0.004 - 1.0);
    double m0 = 0.0;
    double m1 = 0.0;
    const double t_plain = miter::ebcat_tau2(bins.data(), 1U, 8U, 8U, nullptr, 1.0, &m0);
    const double t_sec =
        miter::ebcat_tau2(bins.data(), 1U, 8U, 8U, nullptr, 1.0, &m1, nullptr, 1.0);
    // Plain: ~19.6, all from the one bin (its Newton estimate -250 logits); the ordinary bins'
    // effects (+-0.1 logits) are within their noise. Secant: ~0.24 (that bin's step is 5.5).
    EXPECT_GT(t_plain, 15.0);
    EXPECT_LT(t_sec, 0.05 * t_plain);
    EXPECT_GT(t_sec, 0.0);
    double m2 = 0.0;
    EXPECT_EQ(miter::ebcat_tau2(bins.data(), 1U, 8U, 8U, nullptr, 1.0, &m2, nullptr, 0.0), t_plain);
}

// SMALLH=eb: the pooled leaf prior's tau^2 (DerSimonian-Laird around 0).
TEST(ExpNoise, LeafTau2) {
    // Leaves whose G^2 equal their noise H phi: no evidence of any leaf effect.
    const double cnt[4] = {10.0, 10.0, 10.0, 0.0};
    const double Hs[4] = {2.0, 3.0, 4.0, 0.0};
    const double phi[4] = {1.0, 1.0, 1.0, 1.0};
    const double g_null[4] = {std::sqrt(2.0), -std::sqrt(3.0), 2.0, 0.0};
    EXPECT_NEAR(en::leaf_tau2(4U, cnt, g_null, Hs, phi), 0.0, 1e-12);
    // Effects theta = (1, -1, 2): sum w theta^2 = 2 + 3 + 16 = 21 over noise 3, sum w = 9.
    const double g_sig[4] = {-2.0, 3.0, -8.0, 0.0};
    const double q = 4.0 / 2.0 + 9.0 / 3.0 + 64.0 / 4.0;
    EXPECT_NEAR(en::leaf_tau2(4U, cnt, g_sig, Hs, phi), (q - 3.0) / 9.0, 1e-12);
    EXPECT_TRUE(std::isinf(en::eb_lambda(1.0, 0.0)));
    EXPECT_NEAR(en::eb_lambda(2.0, 4.0), 0.5, 1e-15);
}

// SMALLH smoothness cap: H~ never exceeds max(H, L), L = rows * sup h; near p = 1/2 (H ~ L) the
// step is Newton's again, while the confidently wrong unit keeps its trust-region step.
TEST(ExpNoise, SecantSmoothnessCap) {
    // 10 rows at p = 1/2 with 8 positives: H = L = 2.5, Newton step 1.2; uncapped secant 0.79.
    const double G = 10.0 * 0.5 - 8.0;
    const double H = 10.0 * 0.25;
    EXPECT_LT(-G / en::sec_h(G, H, 1.0), 0.8);
    EXPECT_EQ(en::sec_h(G, H, 1.0, 10.0 * 0.25), H);
    // The pc2 leaf: L = 0.75 > H~ = 0.54: unchanged.
    const double p = 0.004;
    const double G2 = 3.0 * (p - 1.0);
    const double H2 = 3.0 * p * (1.0 - p);
    EXPECT_EQ(en::sec_h(G2, H2, 1.0, 0.75), en::sec_h(G2, H2, 1.0));
    // Never below H, and L <= 0 means no cap.
    EXPECT_EQ(en::sec_h(-3.0, 2.0, 1.0, 1.0), 2.0);
    EXPECT_EQ(en::sec_h(-3.0, 2.0, 1.0, 0.0), en::sec_h(-3.0, 2.0, 1.0));
}
