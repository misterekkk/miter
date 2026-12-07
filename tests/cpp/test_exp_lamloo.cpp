// MITER_EXP_LAMLOO (research switch, core/exp_lamloo.hpp): each symmetric tree's leaf lambda chosen
// by the leave-one-out second-order loss ("loo") or on the half the split search did not see
// ("honest"), with the split search of the next tree using it (gain=lag).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/booster.hpp"
#include "core/exp_lamloo.hpp"
#include "core/symmetric_tree.hpp"
#include "data/dataset.hpp"

namespace {

namespace ll = miter::exp_lamloo;

class ScopedEnv {
public:
    explicit ScopedEnv(std::vector<std::pair<std::string, std::string>> vars)
        : vars_(std::move(vars)) {
        for (const auto& [k, v] : vars_) {
            const char* o = std::getenv(k.c_str()); // NOLINT(concurrency-mt-unsafe)
            old_.emplace_back(o == nullptr ? "" : o);
            set(k, v);
        }
    }
    ~ScopedEnv() {
        for (std::size_t i = 0; i < vars_.size(); ++i) {
            set(vars_[i].first, old_[i]);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ScopedEnv(ScopedEnv&&) = delete;
    ScopedEnv& operator=(ScopedEnv&&) = delete;

private:
    static void set(const std::string& k, const std::string& v) {
        if (v.empty()) {
            unsetenv(k.c_str()); // NOLINT(concurrency-mt-unsafe)
        } else {
            setenv(k.c_str(), v.c_str(), 1); // NOLINT(concurrency-mt-unsafe)
        }
    }
    std::vector<std::pair<std::string, std::string>> vars_;
    std::vector<std::string> old_;
};

TEST(ExpLamLoo, ConfigTokens) {
    {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", ""}});
        EXPECT_EQ(ll::config_from_env().mode, 0);
    }
    {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", "0"}});
        EXPECT_EQ(ll::config_from_env().mode, 0);
    }
    {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", "loo"}});
        const auto c = ll::config_from_env();
        EXPECT_EQ(c.mode, 1);
        EXPECT_TRUE(c.gain_lag);
    }
    {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", "honest,gain=fixed"}});
        const auto c = ll::config_from_env();
        EXPECT_EQ(c.mode, 2);
        EXPECT_FALSE(c.gain_lag);
    }
    for (const char* bad : {"1", "LOO", "loo,", "loo,gain=x", "gain=lag", "honest,loo"}) {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", bad}});
        EXPECT_THROW((void)ll::config_from_env(), std::invalid_argument) << bad;
    }
}

TEST(ExpLamLoo, CriterionClosedForm) {
    // C(lam) = sum -g a / (b + lam) + h a^2 / (2 (b + lam)^2); rows with a = 0 add nothing.
    ll::Rows r;
    r.push(2.0, 1.0, 0.5, 1.0);
    r.push(-1.0, 3.0, -0.25, 0.5);
    r.push(0.0, 0.0, 7.0, 1.0);
    const double lam = 0.5;
    const double u0 = 2.0 / 1.5;
    const double u1 = -1.0 / 3.5;
    const double want = -0.5 * u0 + 0.5 * u0 * u0 + 0.25 * u1 + 0.25 * u1 * u1;
    EXPECT_NEAR(ll::criterion(r, lam), want, 1e-15);
    EXPECT_EQ(ll::criterion(r, std::numeric_limits<double>::infinity()), 0.0);
    // b + lam <= 0 with a != 0: a division by zero hessian, never chosen.
    ll::Rows z;
    z.push(1.0, 0.0, -1.0, 0.0);
    EXPECT_TRUE(std::isinf(ll::criterion(z, 0.0)));
    EXPECT_TRUE(std::isfinite(ll::criterion(z, 1.0)));
}

TEST(ExpLamLoo, ChooseMatchesClosedFormRidge) {
    // Unit hessians, every row's leave-one-out numerator a_i and b_i = d: C = -A / (d + lam) +
    // B / (2 (d + lam)^2) with A = sum g a, B = sum a^2 (h = 1), minimised at d + lam = B / A.
    ll::Rows r;
    std::mt19937 rng(3);
    std::normal_distribution<double> nd(0.0, 1.0);
    double A = 0.0;
    double B = 0.0;
    const double d = 5.0;
    for (int i = 0; i < 400; ++i) {
        const double gi = 0.3 + nd(rng);
        const double ai = 2.0 + nd(rng);
        r.push(ai, d, gi, 1.0);
        A += gi * ai;
        B += ai * ai;
    }
    ASSERT_GT(A, 0.0);
    const double want = B / A - d;
    ASSERT_GT(want, 0.0);
    const auto ch = ll::choose(r, 1.0);
    EXPECT_NEAR(ch.lambda / want, 1.0, 1e-6);
    EXPECT_NEAR(ch.crit, ll::criterion(r, want), 1e-9);
}

TEST(ExpLamLoo, ChooseEdgeCases) {
    // No information (every a = 0): NaN, the caller keeps its value.
    ll::Rows none;
    none.push(0.0, 1.0, 1.0, 1.0);
    EXPECT_TRUE(std::isnan(ll::choose(none, 1.0).lambda));
    EXPECT_TRUE(std::isnan(ll::choose(ll::Rows{}, 1.0).lambda));
    // Held-out gradients opposite to the leave-one-out step (g a < 0): every finite lambda hurts,
    // +inf (no step).
    ll::Rows anti;
    for (int i = 0; i < 10; ++i) {
        anti.push(1.0, 2.0, -1.0, 1.0);
    }
    EXPECT_TRUE(std::isinf(ll::choose(anti, 2.0).lambda));
    // Pure signal, no noise: g a large and h tiny, the best finite lambda is 0.
    ll::Rows sig;
    for (int i = 0; i < 10; ++i) {
        sig.push(10.0, 10.0, 1.0, 1e-6);
    }
    EXPECT_EQ(ll::choose(sig, 1.0).lambda, 0.0);
}

TEST(ExpLamLoo, ChooseRecoversNoiseToSignalRatio) {
    // Gaussian leaves: true leaf step mu_l ~ N(0, tau^2), rows g = -mu_l + noise (sd sigma), h = 1.
    // The Bayes-optimal lambda is sigma^2 / tau^2 = 4; leave-one-out should land near it.
    std::mt19937 rng(11);
    std::normal_distribution<double> nd(0.0, 1.0);
    const double tau = 0.5;
    const double sigma = 1.0;
    const int L = 400;
    const int m = 20;
    ll::Rows r;
    for (int l = 0; l < L; ++l) {
        const double mu = tau * nd(rng);
        std::vector<double> g(m);
        double G = 0.0;
        for (int i = 0; i < m; ++i) {
            g[static_cast<std::size_t>(i)] = -mu + sigma * nd(rng);
            G += g[static_cast<std::size_t>(i)];
        }
        for (int i = 0; i < m; ++i) {
            const double gi = g[static_cast<std::size_t>(i)];
            r.push(G - gi, static_cast<double>(m - 1), gi, 1.0);
        }
    }
    const auto ch = ll::choose(r, static_cast<double>(m));
    EXPECT_GT(ch.lambda, 2.0);
    EXPECT_LT(ch.lambda, 8.0);
}

// Depth-1 regression: rows 0-3 left, 4-7 right, init 3.25: g = (3.25, 3.25, 2.25, 0.25 | -0.75,
// -0.75, -1.75, -5.75), G = (9, -9), H = (4, 4). Leave-one-out: A = sum g (G - g) = 98.5, B =
// sum (G - g)^2 = 387.5, b = 3 for every row, so lambda* = B / A - 3.
miter::TrainResult tiny_fit(double lam, int rounds = 1) {
    const std::vector<double> x = {-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0};
    const std::vector<double> y = {0.0, 0.0, 1.0, 3.0, 4.0, 4.0, 5.0, 9.0};
    const auto ds = miter::Dataset::fit_numeric(x.data(), 8U, 1U, false);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 1;
    prm.min_data_in_leaf = 1;
    prm.lambda_l2 = lam;
    prm.m_mult = 0;
    prm.learning_rate = 1.0;
    prm.n_estimators = rounds;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = 1;
    return miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
}

double leaf0(const miter::Tree& t) {
    return t.oblivious ? t.leaf_values[0] : t.nodes[1].leaf_value;
}

TEST(ExpLamLoo, StoredLeafUsesTheLeaveOneOutLambda) {
    const double want_lam = 387.5 / 98.5 - 3.0;
    const std::string log = ::testing::TempDir() + "lamloo_tiny.log";
    std::remove(log.c_str());
    {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", "loo"}, {"MITER_EXP_LAMLOO_LOG", log}});
        // lambda_l2 no longer sets the leaf (only tree 0's split search, which has one choice
        // here). The golden-section refine resolves log2(lambda) to ~1e-6.
        double first = 0.0;
        for (const double lam : {0.0, 1.0, 50.0}) {
            const auto res = tiny_fit(lam);
            ASSERT_EQ(res.model.trees.size(), 1U);
            const double v = leaf0(res.model.trees[0]);
            EXPECT_NEAR(v, -9.0 / (4.0 + want_lam), 1e-6) << lam;
            if (lam == 0.0) {
                first = v;
            }
            EXPECT_EQ(v, first) << lam;
        }
    }
    std::ifstream in(log);
    std::string line;
    int fits = 0;
    int trees = 0;
    while (std::getline(in, line)) {
        if (line.rfind("fit ", 0) == 0) {
            ++fits;
            continue;
        }
        std::istringstream ss(line);
        std::size_t t = 0;
        std::size_t k = 0;
        double gl = 0.0;
        double chosen = 0.0;
        ss >> t >> k >> gl >> chosen;
        EXPECT_NEAR(chosen, want_lam, 1e-6);
        ++trees;
    }
    EXPECT_EQ(fits, 3);
    EXPECT_EQ(trees, 3);
    std::remove(log.c_str());
}

TEST(ExpLamLoo, OffIsBitIdentical) {
    const auto a = tiny_fit(1.0, 3);
    const ScopedEnv e({{"MITER_EXP_LAMLOO", "0"}});
    const auto b = tiny_fit(1.0, 3);
    ASSERT_EQ(a.model.trees.size(), b.model.trees.size());
    for (std::size_t i = 0; i < a.model.trees.size(); ++i) {
        EXPECT_EQ(leaf0(a.model.trees[i]), leaf0(b.model.trees[i]));
    }
    EXPECT_EQ(a.final_train_scores, b.final_train_scores);
}

// A pc2-like binary fit: 3 % positives, weak signal, depth 6, lambda_l2 = 0 (tiny-hessian leaves).
miter::TrainResult rare_fit(double lam, std::size_t n_rounds, int k_classes = 2,
                            bool shared = false) {
    constexpr std::size_t n = 1500;
    constexpr std::size_t p = 6;
    std::mt19937 rng(5);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x(n * p);
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            x[i * p + j] = nd(rng);
        }
        const double z = 0.7 * x[i * p] + nd(rng);
        if (k_classes == 2) {
            y[i] = (z > 2.4) ? 1.0 : 0.0;
        } else {
            y[i] = static_cast<double>(std::min<int>(k_classes - 1, static_cast<int>(std::floor(
                                                                     std::max(0.0, z + 1.5)))));
        }
    }
    const auto ds = miter::Dataset::fit_numeric(x.data(), n, p, false);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_depth = 6;
    prm.min_data_in_leaf = 1;
    prm.min_sum_hessian_in_leaf = 0.0;
    prm.lambda_l2 = lam;
    prm.learning_rate = 0.1;
    prm.n_estimators = static_cast<int>(n_rounds);
    prm.early_stopping_rounds = 0;
    prm.n_jobs = 1;
    prm.random_state = 9;
    if (k_classes > 2) {
        prm.multiclass_trees =
            shared ? miter::MulticlassTrees::Shared : miter::MulticlassTrees::PerClass;
        return miter::fit_booster(ds, miter::Objective::Multiclass, y, {}, nullptr, {}, {}, prm);
    }
    return miter::fit_booster(ds, miter::Objective::Binary, y, {}, nullptr, {}, {}, prm);
}

double max_abs_leaf(const miter::Model& m) {
    double mx = 0.0;
    for (const auto& t : m.trees) {
        for (const double v : t.leaf_values) {
            mx = std::max(mx, std::fabs(v));
        }
        for (const auto& nd : t.nodes) {
            if (nd.kind == miter::NodeKind::Leaf) {
                mx = std::max(mx, std::fabs(nd.leaf_value));
            }
        }
    }
    return mx;
}

TEST(ExpLamLoo, LambdaZeroRareClassFiniteAndLogged) {
    // Every tree logs one line; scores and leaves stay finite (a +inf lambda gives 0 leaves, never
    // a NaN). How large the steps get is a benchmark question (notes/lambda_loo), not a unit one.
    for (const char* mode : {"loo", "honest", "loo,gain=fixed", "honest,gain=fixed"}) {
        const std::string log = ::testing::TempDir() + "lamloo_rare.log";
        std::remove(log.c_str());
        {
            const ScopedEnv e({{"MITER_EXP_LAMLOO", mode}, {"MITER_EXP_LAMLOO_LOG", log}});
            const auto res = rare_fit(0.0, 30);
            for (const double s : res.final_train_scores) {
                ASSERT_TRUE(std::isfinite(s)) << mode;
            }
            EXPECT_TRUE(std::isfinite(max_abs_leaf(res.model))) << mode;
        }
        std::ifstream in(log);
        std::string line;
        int trees = 0;
        while (std::getline(in, line)) {
            trees += (line.rfind("fit ", 0) == 0) ? 0 : 1;
        }
        EXPECT_EQ(trees, 30) << mode;
        std::remove(log.c_str());
    }
}

TEST(ExpLamLoo, MulticlassPerClassAndSharedRunAndChange) {
    for (const bool shared : {false, true}) {
        const auto off = rare_fit(1.0, 8, 4, shared);
        for (const char* mode : {"loo", "honest"}) {
            const ScopedEnv e({{"MITER_EXP_LAMLOO", mode}});
            const auto on = rare_fit(1.0, 8, 4, shared);
            ASSERT_EQ(on.final_train_scores.size(), off.final_train_scores.size());
            bool differs = false;
            for (std::size_t i = 0; i < on.final_train_scores.size(); ++i) {
                ASSERT_TRUE(std::isfinite(on.final_train_scores[i]));
                differs = differs || on.final_train_scores[i] != off.final_train_scores[i];
            }
            EXPECT_TRUE(differs) << mode << " shared=" << shared;
        }
    }
}

TEST(ExpLamLoo, Reproducible) {
    const ScopedEnv e({{"MITER_EXP_LAMLOO", "honest"}});
    const auto a = rare_fit(1.0, 10);
    const auto b = rare_fit(1.0, 10);
    EXPECT_EQ(a.final_train_scores, b.final_train_scores);
}

TEST(ExpLamLoo, RejectsQhistAndLooF) {
    {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", "loo"}, {"MITER_EXP_LOO_F", "1"}});
        EXPECT_THROW((void)rare_fit(1.0, 2), std::invalid_argument);
    }
    {
        const ScopedEnv e({{"MITER_EXP_LAMLOO", "bogus"}});
        EXPECT_THROW((void)rare_fit(1.0, 2), std::invalid_argument);
    }
}

} // namespace
