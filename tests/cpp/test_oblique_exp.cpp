// Research switches of task DP Block B (MITER_EXP_OBL_GUARD / _CONT / _TREEFEAT / _HONEST).
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/booster.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"

namespace {

// Sets an environment variable for the scope of the object (unset again at the end).
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) { set(value); }
    ~ScopedEnv() { set(nullptr); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ScopedEnv(ScopedEnv&&) = delete;
    ScopedEnv& operator=(ScopedEnv&&) = delete;

private:
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(name_.c_str(), value == nullptr ? "" : value);
#else
        if (value == nullptr) {
            unsetenv(name_.c_str()); // NOLINT(concurrency-mt-unsafe)
        } else {
            setenv(name_.c_str(), value, 1); // NOLINT(concurrency-mt-unsafe)
        }
#endif
    }
    std::string name_;
};

miter::Params sym_params(int threads = 1) {
    miter::Params prm{};
    prm.n_estimators = 20;
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.min_data_in_leaf = 1;
    prm.early_stopping_rounds = 0;
    prm.learning_rate = 0.1;
    prm.n_jobs = threads;
    prm.random_state = 7;
    prm.m_mult = 4;
    prm.honest_min_depth = miter::kHonestOff;
    return prm;
}

// Row-major n x p standard normal features; y from `target(row)`.
template <typename F>
std::vector<double> normal_X(std::size_t n, std::size_t p, std::uint64_t seed,
                             std::vector<double>& y, F target) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::vector<double> X(n * p);
    y.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            X[i * p + j] = norm(rng);
        }
        y[i] = target(&X[i * p]) + 0.1 * norm(rng);
    }
    return X;
}

miter::TrainResult fit_reg(const miter::Dataset& ds, const std::vector<double>& y,
                           const miter::Params& prm) {
    return miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {}, prm);
}

std::string json_of(miter::TrainResult res) {
    res.model.params.n_jobs = 0;
    return miter::model_to_json(res.model);
}

// Oblique levels of compact symmetric trees, as (tree, level).
std::size_t count_oblique(const miter::Model& m) {
    std::size_t c = 0;
    for (const auto& t : m.trees) {
        for (const auto& nd : t.nodes) {
            c += (nd.kind == miter::NodeKind::Oblique) ? 1U : 0U;
        }
    }
    return c;
}

// 1 == 4 threads bitwise and JSON save -> load -> save identical.
void expect_deterministic(const miter::Dataset& ds, const std::vector<double>& y,
                          miter::Params prm) {
    prm.n_jobs = 1;
    const auto r1 = fit_reg(ds, y, prm);
    prm.n_jobs = 4;
    const auto r4 = fit_reg(ds, y, prm);
    EXPECT_EQ(json_of(r1), json_of(r4));
    const std::string js = miter::model_to_json(r1.model);
    EXPECT_EQ(miter::model_to_json(miter::model_from_json(js)), js);
}

// The honest_min_depth half hash (symmetric_tree.cpp honest_in_b).
bool in_b(std::uint64_t seed, std::uint64_t tree, std::uint64_t row) {
    std::uint64_t z = (seed * 0x9E3779B97F4A7C15ULL) ^
                      ((tree + 0xE27E27ULL) * 0xBF58476D1CE4E5B9ULL) ^
                      (row * 0x94D049BB133111EBULL);
    z ^= z >> 30U;
    z *= 0xBF58476D1CE4E5B9ULL;
    z ^= z >> 27U;
    z *= 0x94D049BB133111EBULL;
    z ^= z >> 31U;
    return (z & 1U) != 0U;
}

double sq(double g, double h, double lam) {
    return g * g / (h + lam);
}

} // namespace

TEST(ObliqueExpTest, RejectsMalformedSwitches) {
    std::vector<double> y;
    const auto X = normal_X(200, 4, 1, y, [](const double* r) { return r[0] + r[1]; });
    const auto ds = miter::Dataset::fit_numeric(X.data(), 200, 4, false);
    const auto prm = sym_params();
    {
        const ScopedEnv e("MITER_EXP_OBL_GUARD", "penalty");
        EXPECT_THROW(fit_reg(ds, y, prm), std::invalid_argument);
    }
    {
        const ScopedEnv e("MITER_EXP_OBL_CONT", "1x");
        EXPECT_THROW(fit_reg(ds, y, prm), std::invalid_argument);
    }
    {
        const ScopedEnv e("MITER_EXP_OBL_TREEFEAT", "2");
        EXPECT_THROW(fit_reg(ds, y, prm), std::invalid_argument);
    }
    {
        const ScopedEnv e("MITER_EXP_OBL_HONEST", "yes");
        EXPECT_THROW(fit_reg(ds, y, prm), std::invalid_argument);
    }
    // "0" is off: the same model as unset.
    const std::string base = json_of(fit_reg(ds, y, prm));
    const ScopedEnv e1("MITER_EXP_OBL_GUARD", "0");
    const ScopedEnv e2("MITER_EXP_OBL_CONT", "0");
    const ScopedEnv e3("MITER_EXP_OBL_TREEFEAT", "0");
    const ScopedEnv e4("MITER_EXP_OBL_HONEST", "0");
    EXPECT_EQ(json_of(fit_reg(ds, y, prm)), base);
}

// B4: only features with > T distinct codes enter directions; < 2 of them -> axis-only fit.
TEST(ObliqueExpTest, ContinuousOnlyDirections) {
    constexpr std::size_t n = 3000U;
    constexpr std::size_t p = 5U;
    std::mt19937_64 rng(3);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::vector<double> X(n * p);
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        X[i * p + 0] = norm(rng);                        // continuous
        X[i * p + 1] = norm(rng);                        // continuous
        X[i * p + 2] = static_cast<double>(rng() % 24U); // hour: 24 values
        X[i * p + 3] = static_cast<double>(rng() % 41U); // station-like: 41 values
        X[i * p + 4] = static_cast<double>(rng() % 2U);  // 0/1
        y[i] = 0.1 * X[i * p + 2] + 0.05 * X[i * p + 3] + X[i * p + 4] + X[i * p + 0] +
               X[i * p + 1] + 0.1 * norm(rng);
    }
    const auto ds = miter::Dataset::fit_numeric(X.data(), n, p, false);
    auto prm = sym_params();
    const auto off = fit_reg(ds, y, prm);
    std::set<std::uint32_t> used_off;
    for (const auto& t : off.model.trees) {
        for (const auto& nd : t.nodes) {
            if (nd.kind == miter::NodeKind::Oblique) {
                used_off.insert(nd.oblique_features, nd.oblique_features + nd.oblique_k);
            }
        }
    }
    // Without the switch the discrete features do enter directions.
    EXPECT_TRUE(used_off.count(2U) + used_off.count(3U) + used_off.count(4U) > 0U);
    {
        const ScopedEnv e("MITER_EXP_OBL_CONT", "100");
        const auto on = fit_reg(ds, y, prm);
        EXPECT_GT(count_oblique(on.model), 0U);
        for (const auto& t : on.model.trees) {
            for (const auto& nd : t.nodes) {
                if (nd.kind == miter::NodeKind::Oblique) {
                    for (std::uint8_t q = 0; q < nd.oblique_k; ++q) {
                        EXPECT_LT(nd.oblique_features[q], 2U);
                    }
                }
            }
        }
        expect_deterministic(ds, y, prm);
        // Threshold 23: the 24-value hour counts as continuous, 41 values too, 0/1 not.
        const ScopedEnv e2("MITER_EXP_OBL_CONT", "23");
        const auto on23 = fit_reg(ds, y, prm);
        for (const auto& t : on23.model.trees) {
            for (const auto& nd : t.nodes) {
                if (nd.kind == miter::NodeKind::Oblique) {
                    for (std::uint8_t q = 0; q < nd.oblique_k; ++q) {
                        EXPECT_NE(nd.oblique_features[q], 4U);
                    }
                }
            }
        }
    }
    // One continuous feature (x0) only: the fit is the axis-only fit (m_mult = 0).
    std::vector<double> X1(n * 4U);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < 4U; ++j) {
            X1[i * 4U + j] = X[i * p + (j == 0U ? 0U : j + 1U)];
        }
    }
    const auto ds1 = miter::Dataset::fit_numeric(X1.data(), n, 4U, false);
    auto axis_only = prm;
    axis_only.m_mult = 0;
    auto r_axis = fit_reg(ds1, y, axis_only);
    const ScopedEnv e("MITER_EXP_OBL_CONT", "100");
    const auto r_cont = fit_reg(ds1, y, prm);
    EXPECT_EQ(count_oblique(r_cont.model), 0U);
    r_axis.model.params.m_mult = prm.m_mult;
    EXPECT_EQ(json_of(r_axis), json_of(r_cont));
}

// B6: candidates = 1 new feature + 1-2 features of the earlier levels; no oblique at the root;
// direction size 2-3 whatever k_proj; deterministic.
TEST(ObliqueExpTest, TreeFeatPoolLogic) {
    constexpr std::size_t n = 3000U;
    constexpr std::size_t p = 12U;
    std::vector<double> y;
    const auto X = normal_X(n, p, 5, y, [](const double* r) {
        return r[0] * r[1] + r[2] + r[3] + 0.5 * (r[4] - r[5]);
    });
    const auto ds = miter::Dataset::fit_numeric(X.data(), n, p, false);
    auto prm = sym_params();
    prm.k_proj = 5; // B6 keeps 2-3 features per direction anyway
    const ScopedEnv e("MITER_EXP_OBL_TREEFEAT", "1");
    const auto res = fit_reg(ds, y, prm);
    std::size_t n_obl = 0;
    for (const auto& t : res.model.trees) {
        ASSERT_TRUE(t.oblivious);
        std::set<std::uint32_t> pool;
        for (std::size_t d = 0; d < t.nodes.size(); ++d) {
            const auto& nd = t.nodes[d];
            if (nd.kind == miter::NodeKind::Oblique) {
                ++n_obl;
                EXPECT_GT(d, 0U) << "oblique split at the root (empty pool)";
                ASSERT_GE(nd.oblique_k, 2U);
                ASSERT_LE(nd.oblique_k, 3U);
                std::size_t in_pool = 0;
                for (std::uint8_t q = 0; q < nd.oblique_k; ++q) {
                    in_pool += pool.count(nd.oblique_features[q]);
                }
                // pool <= 3 * 5 < 12 features, so the new feature is always outside the pool.
                EXPECT_EQ(in_pool, static_cast<std::size_t>(nd.oblique_k) - 1U);
                pool.insert(nd.oblique_features, nd.oblique_features + nd.oblique_k);
            } else if (nd.kind == miter::NodeKind::Axis) {
                pool.insert(nd.feature);
            }
        }
    }
    EXPECT_GT(n_obl, 0U);
    expect_deterministic(ds, y, prm);
}

// B6, empty pool past the root: when the earlier levels split only on a categorical feature,
// the level has no oblique candidates.
TEST(ObliqueExpTest, TreeFeatEmptyPoolAfterCategoricalLevel) {
    constexpr std::size_t n = 2000U;
    std::mt19937_64 rng(11);
    std::normal_distribution<double> norm(0.0, 1.0);
    const std::vector<std::string> vocab = {"a", "b", "c", "d"};
    std::vector<double> x0(n);
    std::vector<double> x1(n);
    std::vector<double> x2(n);
    std::vector<std::int32_t> cat(n);
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        x0[i] = norm(rng);
        x1[i] = norm(rng);
        x2[i] = norm(rng);
        cat[i] = static_cast<std::int32_t>(rng() % 4U);
        y[i] = 10.0 * ((cat[i] % 2 == 0) ? 1.0 : -1.0) + 0.3 * (x0[i] + x1[i]) + 0.1 * norm(rng);
    }
    miter::DataConfig cfg{};
    const auto ds = miter::Dataset::fit_mixed(
        n,
        {miter::FeatureKind::Categorical, miter::FeatureKind::Numeric, miter::FeatureKind::Numeric,
         miter::FeatureKind::Numeric},
        {"cat", "x0", "x1", "x2"},
        {{x0.data(), nullptr, 1U}, {x1.data(), nullptr, 1U}, {x2.data(), nullptr, 1U}},
        {{vocab, cat.data()}}, cfg);
    auto prm = sym_params();
    prm.max_depth = 2;
    prm.n_estimators = 10;
    prm.max_ctr_complexity = 0;
    const ScopedEnv e("MITER_EXP_OBL_TREEFEAT", "1");
    const auto res = fit_reg(ds, y, prm);
    std::size_t cat_roots = 0;
    for (const auto& t : res.model.trees) {
        if (!t.nodes.empty() && t.nodes[0].kind == miter::NodeKind::Categorical) {
            ++cat_roots;
            for (const auto& nd : t.nodes) {
                EXPECT_NE(nd.kind, miter::NodeKind::Oblique);
            }
        }
    }
    EXPECT_GT(cat_roots, 0U);
}

// B7: a one-level tree. When the root is oblique, its held-out (half B) gain beats the held-out
// gain of the best half-A axis split (brute force here); on an axis-only signal the oblique
// candidate is rejected and the root is today's axis split.
TEST(ObliqueExpTest, HonestHeldOutDecision) {
    constexpr std::size_t n = 4000U;
    constexpr std::size_t p = 3U;
    auto prm = sym_params();
    prm.n_estimators = 1;
    prm.max_depth = 1;
    const double lam = prm.lambda_l2;
    const auto check = [&](const std::vector<double>& X, const std::vector<double>& y,
                           bool expect_oblique) {
        const auto ds = miter::Dataset::fit_numeric(X.data(), n, p, false);
        const auto plain = fit_reg(ds, y, prm);
        const ScopedEnv e("MITER_EXP_OBL_HONEST", "1");
        const auto res = fit_reg(ds, y, prm);
        ASSERT_EQ(res.model.trees.size(), 1U);
        const auto& root = res.model.trees[0].nodes.at(0);
        // Gradients of tree 0 (L2): g = init - y, h = 1.
        std::vector<double> g(n);
        for (std::size_t i = 0; i < n; ++i) {
            g[i] = static_cast<double>(static_cast<float>(res.model.init_score - y[i]));
        }
        const auto seed = static_cast<std::uint64_t>(prm.random_state);
        // Best axis split on half A (all thresholds of every feature).
        double best_a = -1e300;
        std::size_t best_f = 0;
        int best_b = 0;
        const auto& bins = ds.bins_col_major();
        double ga_all = 0.0;
        double ha_all = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!in_b(seed, 0, i)) {
                ga_all += g[i];
                ha_all += 1.0;
            }
        }
        for (std::size_t f = 0; f < p; ++f) {
            const int nb = ds.binner(f).num_bins;
            for (int b = 0; b + 1 < nb; ++b) {
                double gl = 0.0;
                double hl = 0.0;
                std::size_t cl = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (bins[f * n + i] <= b) {
                        ++cl;
                        if (!in_b(seed, 0, i)) {
                            gl += g[i];
                            hl += 1.0;
                        }
                    }
                }
                if (cl == 0U || cl == n) {
                    continue;
                }
                const double gain =
                    sq(gl, hl, lam) + sq(ga_all - gl, ha_all - hl, lam) - sq(ga_all, ha_all, lam);
                if (gain > best_a) {
                    best_a = gain;
                    best_f = f;
                    best_b = b;
                }
            }
        }
        // Held-out gains on half B.
        double gb[2] = {0.0, 0.0};
        double hb[2] = {0.0, 0.0};
        double ga[2] = {0.0, 0.0};
        double ha[2] = {0.0, 0.0};
        std::vector<double> leaf_pred(n);
        miter::Evaluator::predict_raw(res.model, X.data(), n, p, false, leaf_pred.data(), 0U, 1);
        for (std::size_t i = 0; i < n; ++i) {
            if (!in_b(seed, 0, i)) {
                continue;
            }
            const int s_ax = bins[best_f * n + i] <= best_b ? 0 : 1;
            ga[s_ax] += g[i];
            ha[s_ax] += 1.0;
            // The root's side from the prediction (two leaves with different values).
            const int s_obl =
                (leaf_pred[i] == res.model.trees[0].leaf_values.at(0) + res.model.init_score) ? 0
                                                                                              : 1;
            gb[s_obl] += g[i];
            hb[s_obl] += 1.0;
        }
        const double held_axis =
            sq(ga[0], ha[0], lam) + sq(ga[1], ha[1], lam) - sq(ga[0] + ga[1], ha[0] + ha[1], lam);
        const double held_root =
            sq(gb[0], hb[0], lam) + sq(gb[1], hb[1], lam) - sq(gb[0] + gb[1], hb[0] + hb[1], lam);
        if (expect_oblique) {
            ASSERT_EQ(root.kind, miter::NodeKind::Oblique);
            EXPECT_GT(held_root, held_axis);
            // The threshold is the best of the direction's 64 bin thresholds on half A, with
            // half-A hessians only (half-B rows weigh nothing in the selection).
            const auto& codes = ds.codes_col_major();
            std::vector<std::int64_t> proj(n);
            std::int64_t pmin = INT64_MAX;
            std::int64_t pmax = INT64_MIN;
            for (std::size_t i = 0; i < n; ++i) {
                std::int64_t acc = 0;
                for (std::uint8_t q = 0; q < root.oblique_k; ++q) {
                    acc += static_cast<std::int64_t>(root.oblique_weights[q]) *
                           codes[static_cast<std::size_t>(root.oblique_features[q]) * n + i];
                }
                proj[i] = acc;
                pmin = std::min(pmin, acc);
                pmax = std::max(pmax, acc);
            }
            const std::int64_t range = pmax - pmin + 1;
            double best_g = -1e300;
            std::int64_t best_thr = 0;
            for (int b = 0; b < 63; ++b) {
                const std::int64_t thr =
                    pmin + ((static_cast<std::int64_t>(b + 1) * range + 63) / 64);
                double gl = 0.0;
                double hl = 0.0;
                std::size_t cl = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (proj[i] < thr) {
                        ++cl;
                        if (!in_b(seed, 0, i)) {
                            gl += g[i];
                            hl += 1.0;
                        }
                    }
                }
                if (cl == 0U || cl == n || hl < 1.0 || ha_all - hl < 1.0) {
                    continue;
                }
                const double gain =
                    sq(gl, hl, lam) + sq(ga_all - gl, ha_all - hl, lam) - sq(ga_all, ha_all, lam);
                if (gain > best_g) {
                    best_g = gain;
                    best_thr = thr;
                }
            }
            EXPECT_EQ(static_cast<std::int64_t>(root.threshold_i32), best_thr);
        } else {
            ASSERT_NE(root.kind, miter::NodeKind::Oblique);
            // Rejected: the level keeps today's (all-row) split.
            EXPECT_EQ(miter::model_to_json(plain.model), miter::model_to_json(res.model));
        }
    };
    std::vector<double> y;
    const auto Xo = normal_X(n, p, 21, y, [](const double* r) { return r[0] + r[1]; });
    check(Xo, y, true);
    std::vector<double> y2;
    const auto Xa = normal_X(n, p, 22, y2, [](const double* r) { return r[0] > 0.0 ? 1.0 : 0.0; });
    check(Xa, y2, false);
}

TEST(ObliqueExpTest, HonestDeterministicAndNoOpWithoutOblique) {
    constexpr std::size_t n = 3000U;
    constexpr std::size_t p = 8U;
    std::vector<double> y;
    const auto X = normal_X(n, p, 31, y, [](const double* r) { return r[0] + r[1] - r[2] * r[3]; });
    const auto ds = miter::Dataset::fit_numeric(X.data(), n, p, false);
    auto prm = sym_params();
    auto axis_only = prm;
    axis_only.m_mult = 0;
    const std::string j_axis = json_of(fit_reg(ds, y, axis_only));
    const ScopedEnv e("MITER_EXP_OBL_HONEST", "1");
    EXPECT_EQ(json_of(fit_reg(ds, y, axis_only)), j_axis);
    EXPECT_GT(count_oblique(fit_reg(ds, y, prm).model), 0U);
    expect_deterministic(ds, y, prm);
    // The sampled oblique path (oblique_sample_rows < n) and bagging.
    prm.oblique_sample_rows = 1000;
    expect_deterministic(ds, y, prm);
    prm.bagging_fraction = 0.7;
    expect_deterministic(ds, y, prm);
}

// B1: a one-level tree with an oblique root stores the debiased gain
// sum_c (G_c^2 - n_c s2) / (H_c + lam) - (G^2 - n s2) / (H + lam), s2 = sample variance of g.
TEST(ObliqueExpTest, DebiasedObliqueGain) {
    constexpr std::size_t n = 2000U;
    constexpr std::size_t p = 3U;
    std::vector<double> y;
    const auto X = normal_X(n, p, 41, y, [](const double* r) { return r[0] + r[1]; });
    const auto ds = miter::Dataset::fit_numeric(X.data(), n, p, false);
    auto prm = sym_params();
    prm.n_estimators = 1;
    prm.max_depth = 1;
    const double lam = prm.lambda_l2;
    const ScopedEnv e("MITER_EXP_OBL_GUARD", "deb");
    const auto res = fit_reg(ds, y, prm);
    const auto& root = res.model.trees.at(0).nodes.at(0);
    ASSERT_EQ(root.kind, miter::NodeKind::Oblique);
    std::vector<double> g(n);
    double sg = 0.0;
    double sg2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        g[i] = static_cast<double>(static_cast<float>(res.model.init_score - y[i]));
        sg += g[i];
        sg2 += g[i] * g[i];
    }
    const double nn = static_cast<double>(n);
    const double s2 = (sg2 - sg * sg / nn) / (nn - 1.0);
    std::vector<double> pred(n);
    miter::Evaluator::predict_raw(res.model, X.data(), n, p, false, pred.data(), 0U, 1);
    double gs[2] = {0.0, 0.0};
    double cs[2] = {0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        const int s =
            (pred[i] == res.model.trees[0].leaf_values.at(0) + res.model.init_score) ? 0 : 1;
        gs[s] += g[i];
        cs[s] += 1.0;
    }
    const double deb = (gs[0] * gs[0] - cs[0] * s2) / (cs[0] + lam) +
                       (gs[1] * gs[1] - cs[1] * s2) / (cs[1] + lam) -
                       (sg * sg - nn * s2) / (nn + lam);
    EXPECT_NEAR(root.split_gain, deb, 1e-6 * std::abs(deb));
    // Smaller than the raw gain (the noise term is positive).
    const double raw = sq(gs[0], cs[0], lam) + sq(gs[1], cs[1], lam) - sq(sg, nn, lam);
    EXPECT_LT(root.split_gain, raw);
    auto big = sym_params();
    expect_deterministic(ds, y, big);
    big.oblique_sample_rows = 500;
    expect_deterministic(ds, y, big);
}

// B7 and B1 on an axis-only signal with noise features: both guards keep fewer oblique levels
// than the plain search, which picks some random directions by in-sample chance.
TEST(ObliqueExpTest, GuardsReduceObliqueOnAxisSignal) {
    constexpr std::size_t n = 1500U;
    constexpr std::size_t p = 10U;
    std::vector<double> y;
    const auto X = normal_X(n, p, 51, y, [](const double* r) {
        return (r[0] > 0.0 ? 1.0 : 0.0) + (r[1] > 0.5 ? 0.5 : 0.0);
    });
    const auto ds = miter::Dataset::fit_numeric(X.data(), n, p, false);
    auto prm = sym_params();
    prm.n_estimators = 40;
    const std::size_t plain = count_oblique(fit_reg(ds, y, prm).model);
    std::size_t honest = 0;
    std::size_t deb = 0;
    {
        const ScopedEnv e("MITER_EXP_OBL_HONEST", "1");
        honest = count_oblique(fit_reg(ds, y, prm).model);
    }
    {
        const ScopedEnv e("MITER_EXP_OBL_GUARD", "deb");
        deb = count_oblique(fit_reg(ds, y, prm).model);
    }
    std::printf("oblique levels: plain %zu honest %zu deb %zu\n", plain, honest, deb);
    EXPECT_GT(plain, 0U);
    EXPECT_LT(honest, plain);
    EXPECT_LT(deb, plain);
}
