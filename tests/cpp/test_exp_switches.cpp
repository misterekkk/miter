// Research switches read from the environment at each symmetric fit: MITER_EXP_UGAIN's Q
// histograms under histogram subtraction, MITER_EXP_A2 (leaf shrink) and MITER_EXP_LOO_F
// (leave-one-out training scores).
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/booster.hpp"
#include "core/histogram.hpp"
#include "core/symmetric_internal.hpp"
#include "core/symmetric_tree.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"

namespace {

// Sets environment variables for one scope; restores them (empty = unset for the readers).
class ScopedEnv {
public:
    explicit ScopedEnv(std::vector<std::pair<std::string, std::string>> vars)
        : vars_(std::move(vars)) {
        for (const auto& [k, v] : vars_) {
            const char* old = std::getenv(k.c_str()); // NOLINT(concurrency-mt-unsafe)
            old_.emplace_back(old == nullptr ? std::string() : std::string(old));
            put(k, v);
        }
    }
    ~ScopedEnv() {
        for (std::size_t i = 0; i < vars_.size(); ++i) {
            put(vars_[i].first, old_[i]);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ScopedEnv(ScopedEnv&&) = delete;
    ScopedEnv& operator=(ScopedEnv&&) = delete;

private:
    static void put(const std::string& k, const std::string& v) {
#ifdef _WIN32
        _putenv_s(k.c_str(), v.c_str());
#else
        if (v.empty()) {
            unsetenv(k.c_str()); // NOLINT(concurrency-mt-unsafe)
        } else {
            setenv(k.c_str(), v.c_str(), 1); // NOLINT(concurrency-mt-unsafe)
        }
#endif
    }
    std::vector<std::pair<std::string, std::string>> vars_;
    std::vector<std::string> old_;
};

TEST(ExpUgainTest, QHistogramBySubtractionEqualsDirectSums) {
    // Two levels of a symmetric tree on random rows. Level 1 (2 leaves) is built directly and kept
    // as the parent; level 2 (4 leaves) from the small children's rows plus parent - small. With
    // dyadic gradients every sum is exact, so the two must agree bit for bit.
    constexpr std::size_t n = 997;
    constexpr std::size_t stride = 9;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> bin(0, static_cast<int>(stride) - 1);
    std::uniform_int_distribution<int> side(0, 1);
    std::uniform_int_distribution<int> gi(-40, 40);
    std::vector<std::uint8_t> col(n);
    std::vector<miter::LeafId> id1(n);
    std::vector<miter::LeafId> id2(n);
    std::vector<float> g(n);
    std::vector<float> g2(n);
    std::vector<std::uint32_t> rows(n);
    for (std::size_t t = 0; t < n; ++t) {
        col[t] = static_cast<std::uint8_t>(bin(rng));
        id1[t] = static_cast<miter::LeafId>(side(rng));
        // Leaf 3's children: all rows of parent 1 go right except a few (a small, non-empty side).
        const int s2 = (id1[t] == 1U) ? ((t % 13U == 0U) ? 0 : 1) : side(rng);
        id2[t] = static_cast<miter::LeafId>((id1[t] << 1U) | static_cast<unsigned>(s2));
        g[t] = static_cast<float>(gi(rng)) / 8.0F;
        g2[t] = g[t] * g[t];
        rows[t] = static_cast<std::uint32_t>(t);
    }
    std::vector<miter::HistBin> parent(2 * stride);
    miter::sym_detail::ugain_build_qhist(col.data(), rows.data(), n, true, id1.data(), g2.data(),
                                         2U, stride, parent.data());

    std::int32_t leaf_c[4] = {};
    for (std::size_t t = 0; t < n; ++t) {
        ++leaf_c[id2[t]];
    }
    std::uint8_t small_bit[2] = {};
    for (std::size_t p = 0; p < 2U; ++p) {
        small_bit[p] = (leaf_c[2U * p] <= leaf_c[2U * p + 1U]) ? 0U : 1U;
    }
    std::vector<std::uint32_t> s_rows;
    std::vector<miter::LeafId> s_pairs;
    std::vector<float> s_g;
    for (std::size_t t = 0; t < n; ++t) {
        const miter::LeafId l = id2[t];
        if ((l & 1U) == small_bit[l >> 1U]) {
            s_rows.push_back(static_cast<std::uint32_t>(t));
            s_pairs.push_back(static_cast<miter::LeafId>(l >> 1U));
            s_g.push_back(g[t]);
        }
    }
    std::vector<miter::HistBin> sub(4 * stride);
    miter::sym_detail::ugain_build_qhist_small(col.data(), s_rows.data(), s_pairs.data(),
                                               s_g.data(), s_rows.size(), 2U, stride, sub.data());
    miter::sym_detail::reconstruct_sym_hist_from_small(sub.data(), parent.data(), small_bit, 2U,
                                                       stride, leaf_c);

    std::vector<miter::HistBin> direct(4 * stride);
    miter::sym_detail::ugain_build_qhist(col.data(), rows.data(), n, true, id2.data(), g2.data(),
                                         4U, stride, direct.data());
    for (std::size_t i = 0; i < 4U * stride; ++i) {
        EXPECT_EQ(sub[i].g, direct[i].g) << "bin " << i;
        EXPECT_EQ(sub[i].h, 0.0);
        EXPECT_EQ(sub[i].c, 0);
    }
}

TEST(ExpA2Test, FactorValuesAndGuards) {
    using miter::a2_leaf_factor;
    // Hard: (1 - Q / G^2)_+; soft: G^2 / (G^2 + Q).
    EXPECT_DOUBLE_EQ(a2_leaf_factor(1, 4.0, 4.0), 0.75);
    EXPECT_DOUBLE_EQ(a2_leaf_factor(2, 4.0, 4.0), 0.8);
    EXPECT_DOUBLE_EQ(a2_leaf_factor(1, -4.0, 20.0), 0.0); // |G| <= sqrt(Q): zeroed
    EXPECT_DOUBLE_EQ(a2_leaf_factor(2, -4.0, 16.0), 0.5);
    // One row: Q = g^2 = G^2.
    EXPECT_DOUBLE_EQ(a2_leaf_factor(1, 0.3, 0.3 * 0.3), 0.0);
    EXPECT_DOUBLE_EQ(a2_leaf_factor(2, 0.3, 0.3 * 0.3), 0.5);
    // Guards: G = 0 (value 0 anyway), Q rounding below 0, non-finite.
    EXPECT_DOUBLE_EQ(a2_leaf_factor(1, 0.0, 1.0), 1.0);
    EXPECT_DOUBLE_EQ(a2_leaf_factor(2, 0.0, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(a2_leaf_factor(1, 2.0, -1e-18), 1.0);
    EXPECT_DOUBLE_EQ(a2_leaf_factor(1, 1e200, 1.0), 1.0); // G^2 overflows: no change
    // Q = +inf: full shrink in both forms (consistent).
    EXPECT_DOUBLE_EQ(a2_leaf_factor(1, 2.0, std::numeric_limits<double>::infinity()), 0.0);
    EXPECT_DOUBLE_EQ(a2_leaf_factor(2, 2.0, std::numeric_limits<double>::infinity()), 0.0);
}

// Depth-1 regression: rows 0-3 left, 4-7 right. Returns the fit and its gradients g = init - y.
struct TinyFit {
    miter::TrainResult res;
    std::vector<double> x;
    std::vector<double> y;
};

TinyFit tiny_fit(double lam) {
    TinyFit f;
    f.x = {-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0};
    f.y = {0.0, 0.0, 1.0, 3.0, 4.0, 4.0, 5.0, 9.0};
    const auto ds = miter::Dataset::fit_numeric(f.x.data(), 8U, 1U, false);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 1;
    prm.min_data_in_leaf = 1;
    prm.lambda_l2 = lam;
    prm.m_mult = 0;
    prm.learning_rate = 1.0;
    prm.n_estimators = 1;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = 1;
    f.res = miter::fit_booster(ds, miter::Objective::Regression, f.y, {}, nullptr, {}, {}, prm);
    return f;
}

TEST(ExpA2Test, StoredLeavesAreNewtonTimesFactor) {
    for (const char* mode : {"1", "soft"}) {
        const int m = (std::string(mode) == "1") ? 1 : 2;
        const ScopedEnv env({{"MITER_EXP_A2", mode}});
        const TinyFit f = tiny_fit(0.5);
        const double init = f.res.model.init_score;
        std::vector<double> pred(8);
        miter::Evaluator::predict_raw(f.res.model, f.x.data(), 8U, 1U, false, pred.data());
        for (std::size_t side = 0; side < 2U; ++side) {
            double G = 0.0;
            double Q = 0.0;
            for (std::size_t i = 4U * side; i < 4U * side + 4U; ++i) {
                const auto gi = static_cast<double>(static_cast<float>(init - f.y[i]));
                G += gi;
                Q += gi * gi;
            }
            const double expect = init + (-G / (4.0 + 0.5)) * miter::a2_leaf_factor(m, G, Q);
            EXPECT_NEAR(pred[4U * side], expect, 1e-12) << mode;
            // The training scores use the same stored leaf (LOO_F off).
            EXPECT_EQ(f.res.final_train_scores[4U * side], pred[4U * side]);
        }
    }
}

TEST(ExpLooFTest, TrainScoresMoveByLeaveOneOutValues) {
    for (const char* a2 : {"", "1"}) {
        const ScopedEnv env({{"MITER_EXP_LOO_F", "1"}, {"MITER_EXP_A2", a2}});
        const double lam = 1.0;
        const TinyFit f = tiny_fit(lam);
        const double init = f.res.model.init_score;
        std::vector<double> pred(8);
        miter::Evaluator::predict_raw(f.res.model, f.x.data(), 8U, 1U, false, pred.data());
        for (std::size_t side = 0; side < 2U; ++side) {
            double G = 0.0;
            double Q = 0.0;
            for (std::size_t i = 4U * side; i < 4U * side + 4U; ++i) {
                const auto gi = static_cast<double>(static_cast<float>(init - f.y[i]));
                G += gi;
                Q += gi * gi;
            }
            const int m = (*a2 != '\0') ? 1 : 0;
            const double fac = (m > 0) ? miter::a2_leaf_factor(m, G, Q) : 1.0;
            // The stored leaf is the all-rows value.
            EXPECT_NEAR(pred[4U * side], init + (-G / (4.0 + lam)) * fac, 1e-12);
            for (std::size_t i = 4U * side; i < 4U * side + 4U; ++i) {
                const auto gi = static_cast<double>(static_cast<float>(init - f.y[i]));
                const double loo_fac =
                    (m > 0) ? miter::a2_leaf_factor(m, G - gi, Q - gi * gi) : 1.0;
                EXPECT_NEAR(f.res.final_train_scores[i], init + (-(G - gi) / (3.0 + lam)) * loo_fac,
                            1e-12)
                    << "row " << i << " a2=" << a2;
            }
        }
    }
}

TEST(ExpSwitchesTest, BadValuesThrow) {
    for (const auto& [k, v] : std::vector<std::pair<std::string, std::string>>{
             {"MITER_EXP_A2", "2"}, {"MITER_EXP_A2", "hard"}, {"MITER_EXP_LOO_F", "2"}}) {
        const ScopedEnv env({{k, v}});
        EXPECT_THROW((void)tiny_fit(1.0), std::invalid_argument) << k << "=" << v;
    }
    {
        const ScopedEnv env({{"MITER_EXP_A2", "1"}, {"MITER_EXP_QHIST", "6"}});
        EXPECT_THROW((void)tiny_fit(1.0), std::invalid_argument);
    }
    // Validated for every grow policy (leaf-wise trees ignore valid values).
    for (const auto& [k, v] : std::vector<std::pair<std::string, std::string>>{
             {"MITER_EXP_A2", "bogus"}, {"MITER_EXP_LOO_F", "true"}, {"MITER_EXP_UGAIN", "3"}}) {
        const ScopedEnv env({{k, v}});
        EXPECT_THROW(miter::validate_exp_switches_from_env(), std::invalid_argument) << k;
    }
    {
        const ScopedEnv env({{"MITER_EXP_UGAIN", "1"}, {"MITER_EXP_UGAIN_NOSUB", "2"}});
        EXPECT_THROW(miter::validate_exp_switches_from_env(), std::invalid_argument);
    }
    {
        const ScopedEnv env(
            {{"MITER_EXP_A2", "soft"}, {"MITER_EXP_LOO_F", "1"}, {"MITER_EXP_UGAIN", "2"}});
        EXPECT_NO_THROW(miter::validate_exp_switches_from_env());
    }
}

TEST(ExpSwitchesTest, OblQbinsValues) {
    for (const char* v : {"2", "on", "true"}) {
        const ScopedEnv env({{"MITER_EXP_OBL_QBINS", v}});
        EXPECT_THROW(miter::validate_exp_switches_from_env(), std::invalid_argument) << v;
    }
    for (const char* v : {"", "0", "1"}) {
        const ScopedEnv env({{"MITER_EXP_OBL_QBINS", v}});
        EXPECT_NO_THROW(miter::validate_exp_switches_from_env()) << v;
    }
    {
        // The UGAIN oblique path bins with the equal-count edges too (and its Q histograms).
        const ScopedEnv env({{"MITER_EXP_OBL_QBINS", "1"}, {"MITER_EXP_UGAIN", "pq"}});
        EXPECT_NO_THROW((void)tiny_fit(1.0));
    }
}

// V4 audit item A (fix/v4-triage): BRD=raw's depth probe built a pair split from an unscored
// exp_pair::Seed (feature 0, bin 0, u = 0) and read the edges of a constant column 0 (segfault).
TEST(ExpBrdRawTest, ProbeSkipsAnUnscoredPairSeed) {
    const ScopedEnv env(
        {{"MITER_EXP_UGAIN", "pq"},
         {"MITER_EXP_A2", "1"},
         {"MITER_EXP_EBCAT", "full,ctr=trend"},
         {"MITER_EXP_QB", "dual"},
         {"MITER_EXP_SMALLH", "1"},
         {"MITER_EXP_BRD",
          "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,"
          "obledge,catfix,pairall,catanova,paircat,catpool,catbin,catcomb,raw,hub"}});
    for (const bool binary : {true, false}) {
        constexpr std::size_t n = 200U;
        std::mt19937 rng(7);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> x(2U * n);
        std::vector<double> y(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double z = nd(rng);
            y[i] = binary ? (z > 0.3 ? 1.0 : 0.0) : 2.0 * z + nd(rng);
            x[2U * i] = 1.0; // constant column 0
            x[2U * i + 1U] = binary ? y[i] + nd(rng) : z;
        }
        const auto ds = miter::Dataset::fit_numeric(x.data(), n, 2U, false);
        miter::Params prm{};
        prm.grow_policy = miter::GrowPolicy::Symmetric;
        prm.n_estimators = 30;
        prm.early_stopping_rounds = 0;
        prm.n_jobs = 1;
        const miter::TrainResult res =
            miter::fit_booster(ds, binary ? miter::Objective::Binary : miter::Objective::Regression,
                               y, {}, nullptr, {}, {}, prm);
        EXPECT_GT(res.model.trees.size(), 0U);
    }
}

// Owner 2026-12-16 (fix/v4-triage): MITER_EXP_BRD=nolam reads no lambda_l2. Every V4 statistic uses
// the leaves' unit prior, so a fit at lambda_l2 = 7 is the fit at lambda_l2 = 1, which without the
// token differs from the lambda_l2 = 7 fit.
TEST(ExpBrdNolamTest, LambdaIsNotRead) {
    const std::string brd =
        "units,phi,catsc,obl,core,ebdqw,oblraw,oblnan0,regfaith,oblfine,pair,"
        "obledge,catfix,pairall,catanova,paircat,catpool,catbin,catcomb,raw,hub";
    constexpr std::size_t n = 300U;
    std::mt19937 rng(11);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x(3U * n);
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < 3U; ++j) {
            x[3U * i + j] = nd(rng);
        }
        y[i] = x[3U * i] + 0.5 * x[3U * i + 1U] * x[3U * i + 2U] + 0.5 * nd(rng);
    }
    const auto ds = miter::Dataset::fit_numeric(x.data(), n, 3U, false);
    auto fit = [&](const std::string& b, double lam) {
        const ScopedEnv env({{"MITER_EXP_UGAIN", "pq"},
                             {"MITER_EXP_A2", "1"},
                             {"MITER_EXP_QB", "dual"},
                             {"MITER_EXP_SMALLH", "1"},
                             {"MITER_EXP_BRD", b}});
        miter::Params prm{};
        prm.grow_policy = miter::GrowPolicy::Symmetric;
        prm.n_estimators = 40;
        prm.early_stopping_rounds = 0;
        prm.n_jobs = 1;
        prm.lambda_l2 = lam;
        const miter::TrainResult res = miter::fit_booster(ds, miter::Objective::Regression, y, {},
                                                          nullptr, {}, {}, prm);
        std::vector<double> pred(n);
        miter::Evaluator::predict_raw(res.model, x.data(), n, 3U, false, pred.data());
        return pred;
    };
    EXPECT_EQ(fit(brd + ",nolam", 7.0), fit(brd, 1.0));
    EXPECT_NE(fit(brd, 7.0), fit(brd, 1.0));
}

} // namespace
