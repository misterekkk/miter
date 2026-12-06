// MITER_EXP_A1=sf (A1-SF, research switch, exp/a1sf): A1's p-values recalibrated per family class
// on SFLIP shadows (core/exp_lookelsewhere.hpp: log_hazard, fit_sf, log_p_sf).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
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

// ln V for statistics drawn from theta V^beta ~ Exp(1).
std::vector<double> weibull_logv(double beta, double theta, std::size_t n, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::exponential_distribution<double> ex(1.0);
    std::vector<double> out(n);
    for (auto& x : out) {
        x = (std::log(ex(rng)) - std::log(theta)) / beta;
    }
    return out;
}

TEST(ExpA1SfTest, HazardIsMinusLogOneMinusP) {
    for (const double p : {1e-40, 1e-12, 0.01, 0.3, 0.5, 0.9, 0.999999}) {
        EXPECT_NEAR(std::exp(a1::log_hazard(std::log(p))), -std::log1p(-p), 1e-12 * (1.0 + 1.0 / p))
            << p;
    }
    EXPECT_TRUE(std::isinf(a1::log_hazard(0.0)));
}

TEST(ExpA1SfTest, OffCalibrationIsTheIdentity) {
    const a1::SfCal off{};
    for (const double lp : {-200.0, -5.0, -0.7, -0.01, 0.0}) {
        EXPECT_DOUBLE_EQ(a1::log_p_sf(lp, off), lp);
    }
}

TEST(ExpA1SfTest, FitRecoversTheWeibullParameters) {
    for (const auto& [beta, theta] :
         {std::pair{1.0, 1.0}, std::pair{1.3, 0.2}, std::pair{0.8, 5.0}}) {
        const auto lv = weibull_logv(beta, theta, 20000U, 11U);
        const auto cal = a1::fit_sf(lv, 0.0);
        ASSERT_TRUE(cal.on);
        EXPECT_NEAR(cal.beta, beta, 0.03 * beta) << beta;
        EXPECT_NEAR(std::exp(cal.log_theta), theta, 0.06 * theta) << theta;
        EXPECT_DOUBLE_EQ(cal.log1m_pi, 0.0);
        // Calibrated: p_sf of the null statistics is uniform (checked at a few levels).
        for (const double a : {0.05, 0.25, 0.5}) {
            std::size_t below = 0U;
            for (const double x : lv) {
                // ln p_adj from ln V: p = 1 - exp(-V).
                const double lp = std::log(-std::expm1(-std::exp(x)));
                below += (std::exp(a1::log_p_sf(lp, cal)) <= a) ? 1U : 0U;
            }
            EXPECT_NEAR(static_cast<double>(below) / static_cast<double>(lv.size()), a, 0.015)
                << beta << " " << a;
        }
    }
}

TEST(ExpA1SfTest, FewStatisticsKeepAOneShape) {
    // 6 statistics: the prior on ln beta pulls beta from the plain MLE toward 1 (A1's shape);
    // with many statistics it hardly matters. Under 4 the class is not fitted.
    const auto lv = weibull_logv(2.0, 1.0, 6U, 3U);
    const auto cal = a1::fit_sf(lv, 0.0);
    const auto mle = a1::fit_sf(lv, 0.0, 4U, 1e6);
    ASSERT_TRUE(cal.on);
    EXPECT_GT(cal.beta, 1.0);
    EXPECT_LT(cal.beta, mle.beta - 0.1);
    const auto lv_big = weibull_logv(2.0, 1.0, 5000U, 3U);
    EXPECT_NEAR(a1::fit_sf(lv_big, 0.0).beta, a1::fit_sf(lv_big, 0.0, 4U, 1e6).beta, 0.01);
    EXPECT_FALSE(a1::fit_sf(std::vector<double>(lv.begin(), lv.begin() + 3), 0.0).on);
    EXPECT_FALSE(a1::fit_sf(std::vector<double>(8U, -1.0), 0.0).on); // no spread
}

TEST(ExpA1SfTest, AtomAtPOneScalesTheRest) {
    const auto lv = weibull_logv(1.0, 1.0, 4000U, 5U);
    const auto cal = a1::fit_sf(lv, 1000.0); // pi = 0.2
    ASSERT_TRUE(cal.on);
    EXPECT_NEAR(cal.log1m_pi, std::log(0.8), 1e-12);
    EXPECT_DOUBLE_EQ(a1::log_p_sf(0.0, cal), 0.0); // p_adj = 1 stays 1
    EXPECT_LT(a1::log_p_sf(-1e-9, cal), std::log(0.8) + 1e-6);
}

TEST(ExpA1SfTest, PSfIsMonotoneAndHasAOneTailShape) {
    a1::SfCal cal;
    cal.on = true;
    cal.beta = 1.4;
    cal.log_theta = std::log(0.3);
    cal.log_v0 = std::log(0.01);
    cal.log1m_pi = std::log(0.9);
    double prev = 0.0;
    for (double lp = -0.001; lp > -300.0; lp *= 1.05) {
        const double v = a1::log_p_sf(lp, cal);
        EXPECT_LE(v, prev + 1e-12) << lp;
        prev = v;
    }
    // Beyond the shadows' range (V < V0): ln p_sf = ln p_adj + const (A1's tail, scaled).
    const double c1 = a1::log_p_sf(-50.0, cal) - (-50.0);
    const double c2 = a1::log_p_sf(-200.0, cal) - (-200.0);
    EXPECT_NEAR(c1, c2, 1e-9);
    EXPECT_NEAR(c1, cal.log1m_pi + cal.log_theta + (cal.beta - 1.0) * cal.log_v0, 1e-9);
}

miter::Params small_params() {
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 4;
    prm.min_data_in_leaf = 5;
    prm.m_mult = 0;
    prm.n_estimators = 3;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = 1;
    return prm;
}

TEST(ExpA1SfTest, SwitchParsesAndChangesOnlyWhenOn) {
    constexpr std::size_t kN = 300U;
    constexpr std::size_t kP = 3U;
    std::mt19937_64 rng(9);
    std::normal_distribution<double> nrm(0.0, 1.0);
    std::vector<double> X(kN * kP);
    std::vector<double> y(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        X[i * kP] = static_cast<double>(i % 2U); // one-cut feature
        X[i * kP + 1] = nrm(rng);
        X[i * kP + 2] = static_cast<double>(i % 7U);
        y[i] = nrm(rng) + 0.3 * X[i * kP + 1];
    }
    const auto ds = miter::Dataset::fit_numeric(X.data(), kN, kP, false);
    const auto prm = small_params();
    const auto fit = [&] {
        return miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm)
            .final_train_scores;
    };
    set_env("MITER_EXP_A1", nullptr);
    const auto base = fit();
    set_env("MITER_EXP_A1", "0");
    EXPECT_EQ(fit(), base);
    set_env("MITER_EXP_A1", "sf");
    EXPECT_NO_THROW(miter::validate_exp_switches_from_env());
    const auto sf1 = fit();
    EXPECT_EQ(fit(), sf1); // deterministic
    set_env("MITER_EXP_A1", "SF");
    EXPECT_THROW((void)fit(), std::invalid_argument);
    set_env("MITER_EXP_A1", nullptr);
    EXPECT_EQ(fit(), base);
}

} // namespace
