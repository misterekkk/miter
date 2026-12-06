// MITER_EXP_A1 / MITER_EXP_B2 (research switches, exp/ugain2-b): the closed-form look-elsewhere
// penalties and the B2 level pruning.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/booster.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/symmetric_tree.hpp"
#include "data/dataset.hpp"

namespace {

namespace a1 = miter::exp_a1;

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    (void)_putenv_s(key, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        (void)unsetenv(key); // NOLINT(concurrency-mt-unsafe)
    } else {
        (void)setenv(key, value, 1); // NOLINT(concurrency-mt-unsafe)
    }
#endif
}

TEST(ExpA1Test, ChiSquareTailMatchesKnownValues) {
    EXPECT_NEAR(std::exp(a1::log_chi2_sf(1.0, 3.841458820694124)), 0.05, 1e-12);
    EXPECT_NEAR(std::exp(a1::log_chi2_sf(4.0, 9.487729036781154)), 0.05, 1e-12);
    EXPECT_NEAR(std::exp(a1::log_chi2_sf(2.0, 3.0)), std::exp(-1.5), 1e-14); // chi2_2 = Exp(1/2)
    EXPECT_NEAR(a1::log_chi2_sf(15.0, 15.0), -0.7953632867794405, 1e-10);
    EXPECT_NEAR(a1::log_chi2_sf(1.0, 500.0), -253.33508549913603, 1e-8); // far tail, in logs
    EXPECT_NEAR(a1::log_chi2_sf(2.0, 1e4), -5000.0, 1e-8);
    EXPECT_EQ(a1::log_chi2_sf(3.0, 0.0), 0.0);
}

TEST(ExpA1Test, ScanTailIsMillerSiegmundForOneLeaf) {
    // R maxstat::pLausen92(b, minprop = eps, maxprop = 1 - eps):
    // 4 phi(b) / b + phi(b) (b - 1/b) ln((1 - eps)^2 / eps^2).
    for (const double b : {1.5, 2.0, 3.0, 4.0}) {
        for (const double eps : {0.02, 0.1, 0.25}) {
            const double phi = std::exp(-0.5 * b * b) / std::sqrt(2.0 * std::numbers::pi);
            const double ref =
                4.0 * phi / b +
                phi * (b - 1.0 / b) * std::log((1.0 - eps) * (1.0 - eps) / (eps * eps));
            EXPECT_NEAR(std::exp(a1::log_scan_tail(b * b, 1.0, eps)), ref, 1e-12 * (1.0 + ref));
        }
    }
}

TEST(ExpA1Test, AdjustedPValuesAreBoundedAndTheScoreIncreases) {
    using F = a1::Family;
    for (const double s : {1.0, 2.0, 8.0, 16.0, 32.0, 128.0}) {
        for (const double eps : {1e-4, 0.01, 0.1, 0.45}) {
            double prev = -1e300;
            for (double c = -5.0; c < 8.0 * s + 60.0; c += 0.05) {
                const double cp = std::max(c, 0.0);
                const double lp = a1::log_chi2_sf(s, cp);
                const double la = a1::log_p_adj(F::Scan, cp, s, eps, 254.0);
                EXPECT_GE(la, lp - 1e-12);
                EXPECT_LE(la, lp + std::log(254.0) + 1e-12);
                EXPECT_LE(la, 0.0); // p_adj <= 1
                const double sc = a1::score(F::Scan, c, s, eps, 254.0);
                EXPECT_GE(sc, prev - 1e-12) << "s=" << s << " eps=" << eps << " c=" << c;
                prev = sc;
            }
        }
        for (const double n_cats : {5.0, 16.0, 64.0}) {
            double prev = -1e300;
            for (double c = -5.0; c < 3.0 * s * n_cats + 100.0; c += 0.25) {
                const double sc = a1::score(F::Grouped, c, s, 0.1, n_cats);
                EXPECT_GE(sc, prev) << "s=" << s << " C=" << n_cats << " c=" << c;
                prev = sc;
            }
        }
    }
    // One cutpoint or a binary categorical: the plain chi-square p-value.
    EXPECT_EQ(a1::log_p_adj(F::Scan, 10.0, 1.0, 0.1, 1.0), a1::log_chi2_sf(1.0, 10.0));
    EXPECT_EQ(a1::log_p_adj(F::OneHot, 10.0, 1.0, 0.1, 2.0), a1::log_chi2_sf(1.0, 10.0));
    // Sidak: ~ Bonferroni in the tail, never above 1.
    EXPECT_NEAR(a1::log_p_adj(F::OneHot, 10.0, 1.0, 0.1, 4.0),
                a1::log_chi2_sf(1.0, 10.0) + std::log(4.0), 0.01);
    EXPECT_LT(a1::log_p_adj(F::OneHot, 0.5, 1.0, 0.1, 4.0), 0.0);
    // At the same statistic: more cutpoints score lower; a grouped categorical (the order is
    // chosen by sorting on G/H) lower than an ordered scan of as many cutpoints.
    EXPECT_LT(a1::score(F::Scan, 20.0, 1.0, 0.02, 254.0), a1::score(F::Scan, 20.0, 1.0, 0.02, 7.0));
    EXPECT_LT(a1::score(F::Grouped, 20.0, 1.0, 0.02, 16.0),
              a1::score(F::Scan, 20.0, 1.0, 0.02, 15.0));
    // Score = -2 ln p_adj, i.e. ~ c - 2 ln T + (a term every family shares) for large c.
    EXPECT_NEAR(a1::score(F::Scan, 0.0, 1.0, 0.1, 1.0), 0.0, 1e-12);
    EXPECT_NEAR(a1::score(F::Scan, -3.0, 1.0, 0.1, 1.0), -3.0, 1e-12);
}

// Regression on pure noise over three binary features: B2 grows six levels (re-splits of a used
// feature change nothing) and prunes back; every leaf is -sum(g) / (n + lambda) of its rows.
TEST(ExpB2Test, PrunesNoiseAndMergesLeaves) {
    constexpr std::size_t kN = 200U;
    constexpr std::size_t kP = 3U;
    std::mt19937_64 rng(5);
    std::uniform_int_distribution<int> bit(0, 1);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::vector<double> X(kN * kP);
    std::vector<double> y(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kP; ++j) {
            X[i * kP + j] = static_cast<double>(bit(rng));
        }
        y[i] = nrm(rng);
    }
    const auto ds = miter::Dataset::fit_numeric(X.data(), kN, kP, false);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 6;
    prm.min_data_in_leaf = 1;
    prm.lambda_l2 = 3.0;
    prm.m_mult = 0;
    prm.learning_rate = 1.0;
    prm.n_estimators = 1;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = 1;

    set_env("MITER_EXP_B2", nullptr);
    const auto base =
        miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
    set_env("MITER_EXP_B2", "1");
    const auto b2 =
        miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
    set_env("MITER_EXP_B2", nullptr);
    ASSERT_EQ(b2.model.trees.size(), 1U);
    const std::uint32_t leaves_b2 = b2.model.trees[0].n_leaves;
    EXPECT_LT(leaves_b2, 8U); // fewer cells than the three binary features make
    EXPECT_LE(leaves_b2, base.model.trees[0].n_leaves);

    // Leaf value check from the training scores: rows with the same score share a leaf.
    double f0 = 0.0;
    for (const double v : y) {
        f0 += v;
    }
    f0 /= static_cast<double>(kN);
    std::vector<double> vals(b2.final_train_scores.begin(), b2.final_train_scores.end());
    std::sort(vals.begin(), vals.end());
    vals.erase(std::unique(vals.begin(), vals.end()), vals.end());
    for (const double v : vals) {
        double sum_r = 0.0;
        double cnt = 0.0;
        for (std::size_t i = 0; i < kN; ++i) {
            if (b2.final_train_scores[i] == v) {
                sum_r += y[i] - f0;
                cnt += 1.0;
            }
        }
        EXPECT_NEAR(v - f0, sum_r / (cnt + prm.lambda_l2), 1e-6); // float32 gradients
    }
}

TEST(ExpU2bTest, BadSpecsThrow) {
    const std::vector<double> X = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
    const std::vector<double> y = {0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0};
    const auto ds = miter::Dataset::fit_numeric(X.data(), 8U, 1U, false);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.n_estimators = 1;
    prm.early_stopping_rounds = 0;
    const auto fit = [&] {
        (void)miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
    };
    set_env("MITER_EXP_A1", "q"); // needs MITER_EXP_UGAIN
    EXPECT_THROW(fit(), std::invalid_argument);
    set_env("MITER_EXP_A1", "x");
    EXPECT_THROW(fit(), std::invalid_argument);
    set_env("MITER_EXP_A1", nullptr);
    set_env("MITER_EXP_B2", "pen"); // needs MITER_EXP_PSEL or MITER_EXP_A1
    EXPECT_THROW(fit(), std::invalid_argument);
    set_env("MITER_EXP_A1", "1");
    EXPECT_NO_THROW(fit());
    set_env("MITER_EXP_A1", nullptr);
    set_env("MITER_EXP_B2", nullptr);
}

TEST(ExpU2bTest, BadSpecsThrowForLeafwiseToo) {
    const std::vector<double> X = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0};
    const std::vector<double> y = {0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0};
    const auto ds = miter::Dataset::fit_numeric(X.data(), 8U, 1U, false);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Leafwise;
    prm.n_estimators = 1;
    prm.early_stopping_rounds = 0;
    const auto fit = [&] {
        (void)miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
    };
    for (const char* key : {"MITER_EXP_A1", "MITER_EXP_B2", "MITER_EXP_MAXT", "MITER_EXP_PSEL"}) {
        set_env(key, "bogus");
        EXPECT_THROW(fit(), std::invalid_argument) << key;
        EXPECT_THROW(miter::validate_exp_switches_from_env(), std::invalid_argument) << key;
        set_env(key, nullptr);
    }
    set_env("MITER_EXP_B2", "pen"); // needs MITER_EXP_PSEL or MITER_EXP_A1, leaf-wise too
    EXPECT_THROW(fit(), std::invalid_argument);
    set_env("MITER_EXP_A1", "1");
    EXPECT_NO_THROW(fit()); // valid: ignored by leaf-wise trees
    set_env("MITER_EXP_A1", nullptr);
    set_env("MITER_EXP_B2", nullptr);
    EXPECT_NO_THROW(fit());
}

TEST(ExpB2Test, KeepsTheArgmaxPrefixDepth) {
    const auto keep = [](const std::vector<double>& d) {
        return miter::b2_keep_depth(d.data(), d.size());
    };
    // Audit B: the old bottom-up rule kept 3 here (the tail sum 5 - 10 + 10 counted the removed
    // level); the prefix sums are 0, 10, 15, 5 -> keep 2.
    EXPECT_EQ(keep({10.0, 5.0, -10.0}), 2U);
    EXPECT_EQ(keep({5.0, -3.0, 1.0}), 1U);  // prefixes 0, 5, 2, 3
    EXPECT_EQ(keep({-1.0, 4.0, -2.0}), 2U); // a weak level paid for by the next one
    EXPECT_EQ(keep({-1.0, 0.5, -2.0}), 0U); // never above the root
    EXPECT_EQ(keep({0.0, 0.0}), 0U);        // ties go to the shallower depth
    EXPECT_EQ(keep({3.0, -3.0, 3.0}), 1U);  // 3 = 3: the shallower
    EXPECT_EQ(keep({}), 0U);
}

TEST(ExpA1Test, GroupedWithTwoCategoriesIsTheSingleTest) {
    // C = 2: one partition, the bounds collapse (the old clamp had hi < lo there).
    namespace a1 = miter::exp_a1;
    for (const double c : {0.5, 3.0, 20.0}) {
        EXPECT_NEAR(a1::log_p_adj(a1::Family::Grouped, c, 1.0, 0.1, 2.0), a1::log_chi2_sf(1.0, c),
                    1e-12)
            << c;
    }
}

} // namespace
