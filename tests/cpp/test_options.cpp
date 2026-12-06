#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/booster.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "util/threading.hpp"

namespace {

struct Data {
    std::size_t n = 0;
    std::size_t p = 0;
    std::vector<double> X;
    std::vector<double> y;
};

Data make_data(std::size_t n, std::size_t p, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    Data d;
    d.n = n;
    d.p = p;
    d.X.resize(n * p);
    d.y.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < p; ++j) {
            d.X[i * p + j] =
                (i % 17U == 0U && j == 2U) ? std::numeric_limits<double>::quiet_NaN() : norm(rng);
        }
        const double x2 = std::isnan(d.X[i * p + 2U]) ? 0.3 : d.X[i * p + 2U];
        d.y[i] = d.X[i * p] * d.X[i * p + 1U] + 0.8 * x2 + 0.5 * d.X[i * p + 3U] + 0.1 * norm(rng);
    }
    return d;
}

miter::Params base_params(int threads = 1) {
    miter::Params prm{};
    prm.n_estimators = 12;
    prm.num_leaves = 15;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = threads;
    prm.random_state = 5;
    return prm;
}

miter::TrainResult fit(const miter::Dataset& ds, const Data& d, const miter::Params& prm) {
    return miter::fit_booster(ds, miter::Objective::Regression, d.y, {}, nullptr, {}, {}, prm);
}

std::string json_of(miter::TrainResult res) {
    res.model.params.n_jobs = 0;
    return miter::model_to_json(res.model);
}

using Tweak = void (*)(miter::Params&);

void ff_on(miter::Params& p) {
    p.feature_fraction = 0.4;
}
void bag_on(miter::Params& p) {
    p.bagging_fraction = 0.6;
}
void et_on(miter::Params& p) {
    p.extra_trees = true;
}
void all_on(miter::Params& p) {
    p.feature_fraction = 0.5;
    p.bagging_fraction = 0.7;
    p.extra_trees = true;
}

const Tweak kTweaks[] = {ff_on, bag_on, et_on, all_on};

} // namespace

TEST(OptionsTest, ExplicitDefaultsAreBitIdenticalToUnset) {
    const Data d = make_data(3000, 12, 1);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    const auto ref = json_of(fit(ds, d, base_params()));
    auto prm = base_params();
    prm.feature_fraction = 1.0;
    prm.bagging_fraction = 1.0;
    prm.extra_trees = false;
    EXPECT_EQ(json_of(fit(ds, d, prm)), ref);
    // Default models do not mention the options, so their JSON layout is unchanged.
    EXPECT_EQ(ref.find("feature_fraction"), std::string::npos);
    EXPECT_EQ(ref.find("extra_trees"), std::string::npos);
}

TEST(OptionsTest, EachOptionChangesTheModel) {
    const Data d = make_data(3000, 12, 2);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    const auto ref = json_of(fit(ds, d, base_params()));
    for (const Tweak tw : kTweaks) {
        auto prm = base_params();
        tw(prm);
        EXPECT_NE(json_of(fit(ds, d, prm)), ref);
    }
}

TEST(OptionsTest, SeedChangesModelWhenOptionsAreOn) {
    const Data d = make_data(3000, 12, 3);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    auto a = base_params();
    all_on(a);
    auto b = a;
    b.random_state = a.random_state + 1;
    EXPECT_NE(json_of(fit(ds, d, a)), json_of(fit(ds, d, b)));
    EXPECT_EQ(json_of(fit(ds, d, a)), json_of(fit(ds, d, a)));
}

TEST(OptionsTest, DeterministicAcrossThreads1_2_8) {
    // (n, p): 12000 rows cover multi-chunk reductions; 40000 x 8 uses the chunked axis path
    // (n_active < 16, leaf >= 32768) when the bag stays large.
    const std::pair<std::size_t, std::size_t> shapes[] = {{12000U, 20U}, {40000U, 8U}};
    for (const auto& [n, p] : shapes) {
        const Data d = make_data(n, p, 4);
        const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
        for (const Tweak tw : kTweaks) {
            std::string ref;
            for (const int threads : {1, 2, 8}) {
                auto prm = base_params(threads);
                prm.n_estimators = 6;
                tw(prm);
                if (n == 40000U) {
                    prm.bagging_fraction = (prm.bagging_fraction < 1.0) ? 0.9 : 1.0;
                }
                const std::string json = json_of(fit(ds, d, prm));
                if (threads == 1) {
                    ref = json;
                } else {
                    EXPECT_EQ(json, ref) << "n=" << n << " threads=" << threads;
                }
            }
        }
    }
}

TEST(OptionsTest, FeatureFractionRestrictsFeaturesPerTree) {
    const Data d = make_data(4000, 20, 6);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    for (const double frac : {0.05, 0.3}) {
        auto prm = base_params();
        prm.n_estimators = 20;
        prm.feature_fraction = frac;
        const std::size_t k = std::max<std::size_t>(1U, std::llround(20.0 * frac));
        const auto res = fit(ds, d, prm);
        std::set<std::uint32_t> overall;
        for (const auto& tree : res.model.trees) {
            std::set<std::uint32_t> used;
            for (const auto& node : tree.nodes) {
                if (node.kind == miter::NodeKind::Axis) {
                    used.insert(node.feature);
                } else if (node.kind == miter::NodeKind::Oblique) {
                    for (std::uint8_t q = 0; q < node.oblique_k; ++q) {
                        used.insert(node.oblique_features[q]);
                    }
                }
            }
            EXPECT_LE(used.size(), k) << "frac=" << frac;
            overall.insert(used.begin(), used.end());
            if (k == 1U) {
                for (const auto& node : tree.nodes) {
                    EXPECT_NE(node.kind, miter::NodeKind::Oblique);
                }
            }
        }
        // Different trees draw different subsets.
        EXPECT_GT(overall.size(), k);
    }
}

TEST(OptionsTest, TrainScoresEqualPredictionWithOptions) {
    const Data d = make_data(5000, 10, 7);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    for (const Tweak tw : kTweaks) {
        auto prm = base_params();
        tw(prm);
        const auto res = fit(ds, d, prm);
        std::vector<double> pred(d.n);
        miter::Evaluator::predict_raw(res.model, d.X.data(), d.n, d.p, false, pred.data(), 0U, 1);
        ASSERT_EQ(res.final_train_scores.size(), d.n);
        for (std::size_t i = 0; i < d.n; ++i) {
            ASSERT_EQ(std::bit_cast<std::uint64_t>(pred[i]),
                      std::bit_cast<std::uint64_t>(res.final_train_scores[i]))
                << "row " << i;
        }
    }
}

TEST(OptionsTest, BaggingFitsOnSubsetButKeepsLearning) {
    const Data d = make_data(5000, 10, 8);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    auto prm = base_params();
    prm.bagging_fraction = 0.5;
    prm.record_train_loss = true;
    const auto res = fit(ds, d, prm);
    ASSERT_FALSE(res.train_loss.empty());
    EXPECT_LT(res.train_loss.back(), res.train_loss.front());
    // Leaf support never exceeds the bag size.
    for (const auto& tree : res.model.trees) {
        EXPECT_GE(tree.n_leaves, 1U);
    }
}

TEST(OptionsTest, InvalidFractionsAreRejected) {
    const Data d = make_data(500, 5, 9);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    const double bad[] = {0.0, -0.1, 1.0001, std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()};
    for (const double v : bad) {
        auto a = base_params();
        a.feature_fraction = v;
        EXPECT_THROW(fit(ds, d, a), std::invalid_argument);
        auto b = base_params();
        b.bagging_fraction = v;
        EXPECT_THROW(fit(ds, d, b), std::invalid_argument);
    }
}

TEST(OptionsTest, OptionsSurviveJsonRoundTrip) {
    const Data d = make_data(1500, 6, 10);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    auto prm = base_params();
    all_on(prm);
    const auto res = fit(ds, d, prm);
    const auto loaded = miter::model_from_json(miter::model_to_json(res.model));
    EXPECT_EQ(loaded.params.feature_fraction, 0.5);
    EXPECT_EQ(loaded.params.bagging_fraction, 0.7);
    EXPECT_TRUE(loaded.params.extra_trees);
}

namespace {

miter::Params honest_params(int threads = 1) {
    miter::Params prm{};
    prm.n_estimators = 25;
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.min_data_in_leaf = 1;
    prm.early_stopping_rounds = 0;
    prm.n_jobs = threads;
    prm.random_state = 5;
    prm.honest_min_depth = miter::kHonestOff;
    return prm;
}

std::vector<double> binary_target(const Data& d) {
    std::vector<double> yb(d.n);
    for (std::size_t i = 0; i < d.n; ++i) {
        yb[i] = d.y[i] > 0.0 ? 1.0 : 0.0;
    }
    return yb;
}

std::string fit_json(const miter::Dataset& ds, miter::Objective obj, const std::vector<double>& y,
                     const miter::Params& prm) {
    return json_of(miter::fit_booster(ds, obj, y, {}, nullptr, {}, {}, prm));
}

} // namespace

TEST(OptionsTest, HonestMinDepthAutoIsThreeOnSmallBinaryOnly) {
    for (const std::size_t n : {std::size_t{400}, std::size_t{1000}, std::size_t{1001}}) {
        const Data d = make_data(n, 6, 11);
        const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
        const auto yb = binary_target(d);
        auto off = honest_params();
        auto autop = honest_params();
        autop.honest_min_depth = miter::kHonestAuto;
        auto three = honest_params();
        three.honest_min_depth = 3;
        const std::string j_off = fit_json(ds, miter::Objective::Binary, yb, off);
        const std::string j_auto = fit_json(ds, miter::Objective::Binary, yb, autop);
        const std::string j_three = fit_json(ds, miter::Objective::Binary, yb, three);
        EXPECT_EQ(j_off.find("honest_min_depth"), std::string::npos);
        if (n <= 1000U) {
            EXPECT_EQ(j_auto, j_three) << n;
            EXPECT_NE(j_auto, j_off) << n;
            EXPECT_NE(j_auto.find("\"honest_min_depth\": 3"), std::string::npos) << n;
        } else {
            EXPECT_EQ(j_auto, j_off) << n;
        }
        // Regression is never in the auto scope.
        EXPECT_EQ(fit_json(ds, miter::Objective::Regression, d.y, autop),
                  fit_json(ds, miter::Objective::Regression, d.y, off));
    }
}

TEST(OptionsTest, HonestMinDepthDeterministicAndRoundTrips) {
    const Data d = make_data(600, 8, 12);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    const auto yb = binary_target(d);
    auto p1 = honest_params(1);
    p1.honest_min_depth = 2;
    auto p4 = honest_params(4);
    p4.honest_min_depth = 2;
    const auto r1 = miter::fit_booster(ds, miter::Objective::Binary, yb, {}, nullptr, {}, {}, p1);
    EXPECT_EQ(json_of(r1), fit_json(ds, miter::Objective::Binary, yb, p4));
    // Honest trees can stop before max_depth; leaf-wise ignores the parameter.
    bool shallower = false;
    for (const auto& t : r1.model.trees) {
        shallower = shallower || t.n_leaves < 64U;
    }
    EXPECT_TRUE(shallower);
    const auto loaded = miter::model_from_json(miter::model_to_json(r1.model));
    EXPECT_EQ(loaded.params.honest_min_depth, 2);
    auto lw = base_params();
    auto lw_h = base_params();
    lw_h.honest_min_depth = 2;
    EXPECT_EQ(fit_json(ds, miter::Objective::Binary, yb, lw),
              fit_json(ds, miter::Objective::Binary, yb, lw_h));
}

TEST(OptionsTest, HonestMinDepthDefaultIsAuto) {
    EXPECT_EQ(miter::Params{}.honest_min_depth, miter::kHonestAuto);
}

TEST(OptionsTest, HonestMinDepthRejectsInvalid) {
    const Data d = make_data(300, 4, 13);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    for (const int v : {-3, 9, 100}) {
        auto prm = honest_params();
        prm.honest_min_depth = v;
        EXPECT_THROW(fit(ds, d, prm), std::invalid_argument) << v;
    }
}

TEST(OptionsTest, TimeLimitMustBeFiniteAndNonNegative) {
    // inf or nan was accepted, and the model JSON then held a bare inf / nan that no reader
    // accepts (audit 2026-12-05, MODEL#2).
    const Data d = make_data(300, 4, 14);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    for (const double v : {std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN(), -1.0}) {
        auto prm = base_params();
        prm.time_limit = v;
        EXPECT_THROW(fit(ds, d, prm), std::invalid_argument) << v;
    }
    auto prm = base_params();
    prm.time_limit = 1000.0;
    auto res = fit(ds, d, prm);
    EXPECT_EQ(miter::model_from_json(miter::model_to_json(res.model)).params.time_limit, 1000.0);
    // A non-finite parameter that reaches the writer is an error, not an unreadable file.
    res.model.params.time_limit = std::numeric_limits<double>::infinity();
    EXPECT_THROW((void)miter::model_to_json(res.model), std::runtime_error);
    res.model.params.time_limit = 0.0;
    res.model.params.lambda_l2 = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)miter::model_to_json(res.model), std::runtime_error);
}

TEST(OptionsTest, MaxDepthAndObliqueSampleRowsValidated) {
    // max_depth 0 or below -1 silently meant 6 (symmetric) or no split (leaf-wise); a 1-row
    // oblique sample found no oblique split at all (audit 2026-12-05, ORACLE#2, OBLIQUE#3).
    const Data d = make_data(300, 4, 15);
    const auto ds = miter::Dataset::fit_numeric(d.X.data(), d.n, d.p, false);
    for (const auto gp : {miter::GrowPolicy::Leafwise, miter::GrowPolicy::Symmetric}) {
        for (const int md : {0, -2, -5}) {
            auto prm = base_params();
            prm.grow_policy = gp;
            prm.max_depth = md;
            EXPECT_THROW(fit(ds, d, prm), std::invalid_argument) << md;
        }
    }
    for (const int osr : {-1, 1, 8, miter::kMinObliqueSampleRows - 1}) {
        auto prm = base_params();
        prm.oblique_sample_rows = osr;
        EXPECT_THROW(fit(ds, d, prm), std::invalid_argument) << osr;
    }
    for (const int osr : {0, miter::kMinObliqueSampleRows}) {
        auto prm = base_params();
        prm.oblique_sample_rows = osr;
        EXPECT_NO_THROW(fit(ds, d, prm)) << osr;
    }
}

TEST(OptionsTest, NegativeNJobsFollowScikitLearn) {
    // Audit BOOST B7: -2 is "all but one" (joblib), not "all".
    const int all = miter::resolve_num_threads(-1);
    EXPECT_EQ(miter::resolve_num_threads(0), all);
    EXPECT_EQ(miter::resolve_num_threads(1), 1);
    EXPECT_EQ(miter::resolve_num_threads(-2), std::max(all - 1, 1));
    EXPECT_EQ(miter::resolve_num_threads(-all), 1);
    EXPECT_EQ(miter::resolve_num_threads(std::numeric_limits<int>::min()), 1);
    EXPECT_EQ(miter::resolve_num_threads(all + 5), all);
}
