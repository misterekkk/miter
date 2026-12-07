// MITER_EXP_UGAIN=pq: the pooled-noise model (core/exp_noise.hpp) and the EBCAT pieces it feeds
// (per-leaf noise in the DerSimonian-Laird estimate, posterior variance of a shrunken sum).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

// MITER_EXP_EBCAT=pool: with one leaf the two-level model is ebcat_tau2's model (tau_g^2 = 0).
TEST(ExpNoise, EbcatPoolOneLeafEqualsDerSimonianLaird) {
    std::vector<miter::HistBin> hist(8);
    const double means[6] = {0.3, -0.3, 0.1, -0.1, 0.2, -0.2};
    for (int b = 0; b < 6; ++b) {
        hist[static_cast<std::size_t>(b)] = {20.0 * means[b], 20.0, 20};
    }
    const double v = 1.0;
    double m = 0.0;
    const double tau2 = miter::ebcat_tau2(hist.data(), 1U, 8U, 8U, nullptr, v, &m, &v);
    double m2 = 0.0;
    std::vector<double> gt(8);
    std::vector<double> pv(8);
    ASSERT_TRUE(miter::ebcat_pool(hist.data(), 1U, 8U, 8U, nullptr, &v, &m2, gt.data(), pv.data()));
    EXPECT_NEAR(m2, m, 1e-15);
    for (int b = 0; b < 6; ++b) {
        const auto& hb = hist[static_cast<std::size_t>(b)];
        EXPECT_NEAR(gt[static_cast<std::size_t>(b)], miter::ebcat_shrunk_g(hb.g, hb.h, m, tau2, v),
                    1e-12);
        EXPECT_NEAR(pv[static_cast<std::size_t>(b)], miter::ebcat_post_var(hb.h, tau2, v), 1e-12);
    }
    EXPECT_EQ(gt[7], 0.0);
    // Noise variance 2: no evidence (as ebcat_tau2 = 0).
    const double v2 = 2.0;
    EXPECT_FALSE(
        miter::ebcat_pool(hist.data(), 1U, 8U, 8U, nullptr, &v2, &m2, gt.data(), pv.data()));
}

// MITER_EXP_EBCAT=pool: an effect shared by many small leaves is pooled over them (shrunk with
// the bin's summed hessian), where the per-cell model shrinks each tiny cell on its own.
TEST(ExpNoise, EbcatPoolSharedEffectAcrossLeaves) {
    const std::size_t L = 16U;
    const std::size_t nb = 4U;
    std::vector<miter::HistBin> hist(L * nb);
    const double eff[4] = {0.4, -0.4, 0.2, -0.2};
    for (std::size_t l = 0; l < L; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            hist[l * nb + b] = {3.0 * eff[b], 3.0, 3}; // 3 rows per cell, same effect in every leaf
        }
    }
    std::vector<double> v(L, 1.0);
    std::vector<double> m(L);
    std::vector<double> gt(L * nb);
    std::vector<double> pv(L * nb);
    ASSERT_TRUE(miter::ebcat_pool(hist.data(), L, nb, nb, nullptr, v.data(), m.data(), gt.data(),
                                  pv.data()));
    std::vector<double> m1(L);
    const double tau2 =
        miter::ebcat_tau2(hist.data(), L, nb, nb, nullptr, 1.0, m1.data(), v.data());
    const double cell = miter::ebcat_shrunk_g(3.0 * 0.4, 3.0, m1[0], tau2, 1.0);
    // pooled: alpha's noise 1 / 48, much closer to the raw 1.2 than the per-cell shrink
    EXPECT_GT(gt[0], cell);
    EXPECT_LT(gt[0], 1.2 + 1e-12);
    EXPECT_GT(gt[0], 0.8 * 1.2); // tau_a^2 / (tau_a^2 + 1 / 48) ~ 0.84; per cell ~ 0.23
}

// MITER_EXP_EBCAT=pool,tot / totg: one leaf is the per-cell model either way; with two leaves that
// agree, the bins' moment alone (q 4.1 on 3 df) passes its own gate, but the full table (q 4.1 on 6
// df) shows no between-cell variance, so the single total gate says no evidence.
TEST(ExpNoise, EbcatPoolTotalGate) {
    std::vector<miter::HistBin> one(8);
    const double means[6] = {0.3, -0.3, 0.1, -0.1, 0.2, -0.2};
    for (int b = 0; b < 6; ++b) {
        one[static_cast<std::size_t>(b)] = {20.0 * means[b], 20.0, 20};
    }
    const double v = 1.0;
    double m1 = 0.0;
    double m2 = 0.0;
    std::vector<double> gt1(8);
    std::vector<double> pv1(8);
    std::vector<double> gt2(8);
    std::vector<double> pv2(8);
    ASSERT_TRUE(
        miter::ebcat_pool(one.data(), 1U, 8U, 8U, nullptr, &v, &m1, gt1.data(), pv1.data()));
    ASSERT_TRUE(miter::ebcat_pool(one.data(), 1U, 8U, 8U, nullptr, &v, &m2, gt2.data(), pv2.data(),
                                  nullptr, 1));
    for (std::size_t b = 0; b < 8U; ++b) {
        EXPECT_NEAR(gt2[b], gt1[b], 1e-12);
        EXPECT_NEAR(pv2[b], pv1[b], 1e-12);
    }
    const double d[4] = {0.2, -0.2, 0.25, -0.25};
    std::vector<miter::HistBin> two(8);
    for (std::size_t l = 0; l < 2U; ++l) {
        for (std::size_t b = 0; b < 4U; ++b) {
            two[l * 4U + b] = {10.0 * d[b], 10.0, 10};
        }
    }
    const double vv[2] = {1.0, 1.0};
    double mm[2];
    std::vector<double> gt(8);
    std::vector<double> pv(8);
    EXPECT_TRUE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gt.data(), pv.data()));
    EXPECT_FALSE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gt.data(), pv.data(),
                                   nullptr, 1));
    // "totg": alpha keeps its own gate; tau_g^2 = 0 (no total evidence), as pool's here, so the
    // two agree.
    std::vector<double> gtg(8);
    std::vector<double> pvg(8);
    ASSERT_TRUE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gt.data(), pv.data()));
    ASSERT_TRUE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gtg.data(), pvg.data(),
                                  nullptr, 2));
    for (std::size_t i = 0; i < 8U; ++i) {
        EXPECT_NEAR(gtg[i], gt[i], 1e-12);
        EXPECT_NEAR(pvg[i], pv[i], 1e-12);
    }
}

// MITER_EXP_EBCAT=pool,share: the running pool is the DerSimonian-Laird meta-analysis of the
// tables' raw tau_g^2 moments; a prior with omega^2 = 0 sets every table's tau_g^2 to mu vbar.
TEST(ExpNoise, EbcatPoolSharedVariancePrior) {
    miter::EbVarPool pool;
    miter::EbVarShare pr;
    EXPECT_FALSE(pool.prior(pr));
    pool.add(0.5, 1.0);
    pool.add(std::numeric_limits<double>::quiet_NaN(), 1.0); // no within-bin df: ignored
    EXPECT_FALSE(pool.prior(pr));
    pool.add(0.5, 4.0);
    ASSERT_TRUE(pool.prior(pr));
    EXPECT_NEAR(pr.mu, 0.5, 1e-15); // omega^2 = 0: the random-effects mean is the fixed one
    EXPECT_EQ(pr.omega2, 0.0);
    pool.add(10.0, 0.01); // far from the others: between-table spread
    ASSERT_TRUE(pool.prior(pr));
    EXPECT_GT(pr.omega2, 0.0);
    // Two leaves with opposite category effects: pool sees a leaf-specific (gamma) variance.
    const double d[4] = {0.5, -0.5, 0.4, -0.4};
    std::vector<miter::HistBin> two(8);
    for (std::size_t l = 0; l < 2U; ++l) {
        for (std::size_t b = 0; b < 4U; ++b) {
            const double e = (l == 0U) ? d[b] : -d[b];
            two[l * 4U + b] = {20.0 * e, 20.0, 20};
        }
    }
    const double vv[2] = {1.0, 1.0};
    double mm[2];
    double raw[2];
    std::vector<double> gp(8);
    std::vector<double> pp(8);
    std::vector<double> gs(8);
    std::vector<double> ps(8);
    ASSERT_TRUE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gp.data(), pp.data(),
                                  nullptr, 0, nullptr, raw));
    EXPECT_GT(raw[0], 0.0);
    EXPECT_GT(raw[1], 0.0);
    const miter::EbVarShare zero{};
    // A zero prior (all earlier tables null, no spread) removes the interaction: no evidence left.
    EXPECT_FALSE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gs.data(), ps.data(),
                                   nullptr, 3, &zero));
    // Without a prior, share is pool.
    ASSERT_TRUE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gs.data(), ps.data(),
                                  nullptr, 3, nullptr));
    for (std::size_t i = 0; i < 8U; ++i) {
        EXPECT_EQ(gs[i], gp[i]);
    }
    // A prior centred on this table's own estimate with no spread keeps it.
    const miter::EbVarShare own{raw[0], 0.0};
    ASSERT_TRUE(miter::ebcat_pool(two.data(), 2U, 4U, 4U, nullptr, vv, mm, gs.data(), ps.data(),
                                  nullptr, 3, &own));
    for (std::size_t i = 0; i < 8U; ++i) {
        EXPECT_NEAR(gs[i], gp[i], 1e-9);
    }
}

// MITER_EXP_EBCAT=share: the incremental random-effects mean (power sums at an anchor) equals
// the direct sum over all tables to rounding, with O(1) amortised rebuilds.
TEST(ExpNoise, EbVarPoolIncrementalMatchesDirect) {
    miter::EbVarPool pool;
    std::uint64_t z = 12345U;
    const auto unif = [&z]() {
        z = z * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(z >> 11U) * 0x1.0p-53;
    };
    double worst = 0.0;
    for (int j = 0; j < 3000; ++j) {
        const double v = 1e-5 * (0.2 + 5.0 * unif() * unif());
        const double r = 0.004 + 0.01 * (unif() - 0.5) + 0.003 * (unif() - 0.5);
        pool.add(r, v);
        miter::EbVarShare pr;
        if (!pool.prior(pr)) {
            continue;
        }
        double sw = 0.0;
        double swx = 0.0;
        for (std::size_t i = 0; i < pool.rho.size(); ++i) {
            const double w = 1.0 / (pool.var[i] + pr.omega2);
            sw += w;
            swx += w * pool.rho[i];
        }
        worst = std::max(worst, std::abs(pr.mu - swx / sw) / std::abs(swx / sw));
    }
    EXPECT_LT(worst, 1e-12);
    EXPECT_LT(pool.rebuilds, 300U); // vs 3000 direct passes
}

// MITER_EXP_EBLEAF: flat prior with tau2 = 0 gives every leaf the root mean; hier on a one-level
// tree with a strong split keeps the leaves near their own means; hier0 / flat0 ignore bar.
TEST(ExpNoise, EbleafPosterior) {
    const double G0[2] = {10.0, 10.0};
    const double H[2] = {100.0, 100.0};
    const double phi[2] = {1.0, 1.0};
    const double bar[8] = {};
    double post[2];
    en::ebleaf_post(1, 1U, G0, H, phi, bar, post); // equal means: no spread, tau2 = 0
    EXPECT_NEAR(post[0], 0.1, 1e-12);
    EXPECT_NEAR(post[1], 0.1, 1e-12);
    const double G1[2] = {100.0, -100.0}; // means +1 / -1, noise var 0.01 each
    for (int mode : {1, 3, 4}) {
        en::ebleaf_post(mode, 1U, G1, H, phi, bar, post);
        EXPECT_GT(post[0], 0.97) << mode;
        EXPECT_LT(post[1], -0.97) << mode;
        EXPECT_LE(post[0], 1.0 + 1e-12) << mode;
    }
    // A level whose gain is below its null bar collapses to the parent under hier / flat.
    const double big_bar[8] = {1e9};
    en::ebleaf_post(3, 1U, G1, H, phi, big_bar, post);
    EXPECT_NEAR(post[0], 0.0, 1e-9);
    en::ebleaf_post(4, 1U, G1, H, phi, big_bar, post); // hier0 ignores the bar
    EXPECT_GT(post[0], 0.97);
    // Empty leaf: 0.
    const double H2[2] = {100.0, 0.0};
    en::ebleaf_post(3, 1U, G1, H2, phi, bar, post);
    EXPECT_EQ(post[1], 0.0);
}

// MITER_EXP_EBLEAF ml: tau^2 by ML on sibling contrasts. A one-level tree with a strong split keeps
// its leaves; equal means give tau^2 = 0. On a two-level tree whose second level has one precise
// contrast with no spread and one contrast of two tiny-H children with a huge raw difference, the
// moments estimate of tau_2^2 is carried by the tiny-H pair; ML weights it by its precision.
TEST(ExpNoise, EbleafMlContrasts) {
    const double bar[8] = {};
    double post[4];
    double tau2[9];
    const double H[2] = {100.0, 100.0};
    const double phi[2] = {1.0, 1.0};
    const double G1[2] = {100.0, -100.0};
    en::ebleaf_post(4, 1U, G1, H, phi, bar, post, tau2, true);
    EXPECT_NEAR(tau2[1], 0.5 * (4.0 - 0.02), 1e-9); // one contrast: (c^2 - s^2) / 2
    EXPECT_GT(post[0], 0.97);
    EXPECT_LT(post[1], -0.97);
    const double G0[2] = {10.0, 10.0};
    en::ebleaf_post(4, 1U, G0, H, phi, bar, post, tau2, true);
    EXPECT_EQ(tau2[1], 0.0);
    EXPECT_NEAR(post[0], 0.1, 1e-12);
    // Leaves 0, 1: H 100, means 0.1 / -0.1 (noise var 0.01 each). Leaves 2, 3: H 0.01, means
    // +250 / -250 with sandwich-sized noise phi 250 (var 25000 each): the moments estimate is
    // carried by the tiny-H pair (G^2 / H large), ML weights it by its precision.
    const double G2[4] = {10.0, -10.0, 2.5, -2.5};
    const double H4[4] = {100.0, 100.0, 0.01, 0.01};
    const double phi4[4] = {1.0, 1.0, 250.0, 250.0};
    double t_mom[9];
    double t_ml[9];
    en::ebleaf_post(4, 2U, G2, H4, phi4, bar, post, t_mom, false);
    en::ebleaf_post(4, 2U, G2, H4, phi4, bar, post, t_ml, true);
    EXPECT_GT(t_mom[2], 5.0);
    EXPECT_LT(t_ml[2], 0.1);
    EXPECT_GE(t_ml[2], 0.0);
    // The ML equation holds at the solution: sum_p (t_p - x) / (s_p^2 + 2 x)^2 = 0.
    const double x = t_ml[2];
    const double ta = 0.5 * (0.04 - 0.02);
    const double tb = 0.5 * (250000.0 - 50000.0);
    const double va = 0.02 + 2.0 * x;
    const double vb = 50000.0 + 2.0 * x;
    EXPECT_NEAR(((ta - x) / (va * va) + (tb - x) / (vb * vb)) * va * va, 0.0, 1e-9);
}

// MITER_EXP_EBLEAF sand / sand1: sand keeps Q; sand1 keeps the centered part plus (G / n)^2.
TEST(ExpNoise, EbleafSandQ) {
    EXPECT_EQ(en::sand_q(1, 2.98, -2.988, 3.0), 2.98);
    // Three identical rows: centered part 0, so sand1 = (G / n)^2.
    const double g = -0.996;
    EXPECT_NEAR(en::sand_q(2, 3.0 * g * g, 3.0 * g, 3.0), g * g, 1e-12);
    EXPECT_NEAR(en::sand_q(2, 5.0, 2.0, 1.0), 5.0, 1e-12); // one row: Q itself
    EXPECT_GE(en::sand_q(2, 4.0, 4.0, 4.0), 0.0);
}

// MITER_EXP_EBCAT=unb: the sampling-noise variance of a shrunken sum with fixed weights. One leaf:
// the pooled model's cell variance equals the per-cell B^2 h v; B -> 1 gives h v (UGAIN's Q).
TEST(ExpNoise, EbcatNoiseVarianceOfShrunkenSum) {
    EXPECT_NEAR(miter::ebcat_noise_var(20.0, 1e12, 2.0), 40.0, 1e-6);
    EXPECT_EQ(miter::ebcat_noise_var(20.0, 0.0, 2.0), 0.0);
    EXPECT_NEAR(miter::ebcat_noise_var(20.0, 0.1, 2.0), 0.25 * 20.0 * 2.0, 1e-12);
    std::vector<miter::HistBin> hist(8);
    const double means[6] = {0.3, -0.3, 0.1, -0.1, 0.2, -0.2};
    for (int b = 0; b < 6; ++b) {
        hist[static_cast<std::size_t>(b)] = {20.0 * means[b], 20.0, 20};
    }
    const double v = 1.0;
    double m = 0.0;
    const double tau2 = miter::ebcat_tau2(hist.data(), 1U, 8U, 8U, nullptr, v, &m, &v);
    std::vector<double> gt(8);
    std::vector<double> pv(8);
    std::vector<double> nv(8);
    ASSERT_TRUE(miter::ebcat_pool(hist.data(), 1U, 8U, 8U, nullptr, &v, &m, gt.data(), pv.data(),
                                  nv.data()));
    for (int b = 0; b < 6; ++b) {
        EXPECT_NEAR(nv[static_cast<std::size_t>(b)], miter::ebcat_noise_var(20.0, tau2, v), 1e-12);
    }
}
