// MITER_EXP_CATROUTE (research switch): routes of categorical codes a split never saw in
// training. Unit tests of the route weights, then trained models: training unchanged, the
// mixture on absent codes, MISSING with and without training rows, JSON format 4, the oblivious
// form, and lignum bit for bit.
#include <lignum/lignum.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/booster.hpp"
#include "core/categorical.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "model/lignum_bridge.hpp"
#include "model/oblivious.hpp"

namespace {

class ScopedCatRoute {
public:
    explicit ScopedCatRoute(const char* value) {
        const char* old = std::getenv("MITER_EXP_CATROUTE"); // NOLINT(concurrency-mt-unsafe)
        had_ = old != nullptr;
        old_ = had_ ? old : "";
        set(value);
    }
    ~ScopedCatRoute() { set(had_ ? old_.c_str() : nullptr); }
    ScopedCatRoute(const ScopedCatRoute&) = delete;
    ScopedCatRoute& operator=(const ScopedCatRoute&) = delete;
    ScopedCatRoute(ScopedCatRoute&&) = delete;
    ScopedCatRoute& operator=(ScopedCatRoute&&) = delete;

private:
    static void set(const char* v) {
#ifdef _WIN32
        _putenv_s("MITER_EXP_CATROUTE", v == nullptr ? "" : v);
#else
        if (v == nullptr) {
            unsetenv("MITER_EXP_CATROUTE"); // NOLINT(concurrency-mt-unsafe)
        } else {
            setenv("MITER_EXP_CATROUTE", v, 1); // NOLINT(concurrency-mt-unsafe)
        }
#endif
    }
    bool had_ = false;
    std::string old_;
};

std::uint64_t bits(double x) {
    return std::bit_cast<std::uint64_t>(x);
}

TEST(CatRouteTest, EnvironmentValues) {
    {
        const ScopedCatRoute env(nullptr);
        EXPECT_EQ(miter::catroute_mode_from_env(), miter::kCatRouteOff);
    }
    {
        const ScopedCatRoute env("0");
        EXPECT_EQ(miter::catroute_mode_from_env(), miter::kCatRouteOff);
    }
    {
        const ScopedCatRoute env("1");
        EXPECT_EQ(miter::catroute_mode_from_env(), miter::kCatRouteEb);
    }
    {
        const ScopedCatRoute env("eb");
        EXPECT_EQ(miter::catroute_mode_from_env(), miter::kCatRouteEb);
    }
    {
        const ScopedCatRoute env("h");
        EXPECT_EQ(miter::catroute_mode_from_env(), miter::kCatRouteHessian);
    }
    {
        const ScopedCatRoute env("lvl");
        EXPECT_EQ(miter::catroute_mode_from_env(), miter::kCatRouteLevels);
    }
    {
        const ScopedCatRoute env("yes");
        EXPECT_THROW((void)miter::catroute_mode_from_env(), std::invalid_argument);
    }
}

// One leaf, five codes: 0 left (h 10), 1 absent (in the left set by default_go_left), 2 right
// (h 30), 3 right (h 2.5), 4 = MISSING absent.
TEST(CatRouteTest, RouteWeightsPerMode) {
    std::vector<miter::HistBin> fh(5);
    fh[0] = {-4.0, 10.0, 10};
    fh[2] = {9.0, 30.0, 30};
    fh[3] = {1.0, 2.5, 5};
    miter::CatSplitCandidate base;
    base.valid = true;
    base.default_go_left = true;
    miter::cat_bitset_set(base.left_bitset, 0);
    miter::cat_bitset_set(base.left_bitset, 1);

    miter::CatSplitCandidate off = base;
    miter::cat_route_fill(off, fh.data(), 1U, 5U, 5U, nullptr, miter::kCatRouteOff, 1.0);
    EXPECT_LT(off.route_left, 0.0);

    miter::CatSplitCandidate h = base;
    miter::cat_route_fill(h, fh.data(), 1U, 5U, 5U, nullptr, miter::kCatRouteHessian, 1.0);
    EXPECT_TRUE(miter::cat_bitset_test(h.absent_bitset, 1));
    EXPECT_TRUE(miter::cat_bitset_test(h.absent_bitset, 4));
    EXPECT_FALSE(miter::cat_bitset_test(h.absent_bitset, 0));
    EXPECT_FALSE(miter::cat_bitset_test(h.absent_bitset, 2));
    EXPECT_DOUBLE_EQ(h.route_left, 10.0 / 42.5);

    miter::CatSplitCandidate lvl = base;
    miter::cat_route_fill(lvl, fh.data(), 1U, 5U, 5U, nullptr, miter::kCatRouteLevels, 1.0);
    EXPECT_DOUBLE_EQ(lvl.route_left, 1.0 / 3.0);

    // eb: the cells' effective sample sizes h / (1 + h tau2 / v) with tau2 of ebcat_tau2.
    const double v = 0.05;
    double m = 0.0;
    const double tau2 = miter::ebcat_tau2(fh.data(), 1U, 5U, 5U, nullptr, v, &m);
    ASSERT_GT(tau2, 0.0);
    const auto ess = [&](double hh) { return hh / (1.0 + hh * tau2 / v); };
    miter::CatSplitCandidate eb = base;
    miter::cat_route_fill(eb, fh.data(), 1U, 5U, 5U, nullptr, miter::kCatRouteEb, v);
    EXPECT_DOUBLE_EQ(eb.route_left, ess(10.0) / (ess(10.0) + ess(30.0) + ess(2.5)));
    // Large noise: tau2 = 0, the hessian mass.
    miter::CatSplitCandidate eb0 = base;
    miter::cat_route_fill(eb0, fh.data(), 1U, 5U, 5U, nullptr, miter::kCatRouteEb, 1e6);
    EXPECT_DOUBLE_EQ(eb0.route_left, h.route_left);

    // Symmetric level: two leaves pooled, a leaf with c = 0 skipped; code 3 has rows in leaf 1 only
    // (present at the level).
    std::vector<miter::HistBin> two(15);
    two[0] = {-1.0, 4.0, 4};
    two[2] = {2.0, 6.0, 6};
    two[5 + 3] = {1.0, 5.0, 5};
    two[5 + 0] = {0.5, 1.0, 1};
    two[10 + 1] = {7.0, 7.0, 7}; // leaf 2 is empty (leaf_c = 0): ignored
    const std::int32_t leaf_c[3] = {10, 6, 0};
    miter::CatSplitCandidate lv = base;
    miter::cat_route_fill(lv, two.data(), 3U, 5U, 5U, leaf_c, miter::kCatRouteHessian, 1.0);
    EXPECT_TRUE(miter::cat_bitset_test(lv.absent_bitset, 1));
    EXPECT_FALSE(miter::cat_bitset_test(lv.absent_bitset, 3));
    EXPECT_DOUBLE_EQ(lv.route_left, 5.0 / 16.0);

    // No mass at all: default_go_left.
    std::vector<miter::HistBin> none(5);
    miter::CatSplitCandidate z = base;
    miter::cat_route_fill(z, none.data(), 1U, 5U, 5U, nullptr, miter::kCatRouteHessian, 1.0);
    EXPECT_EQ(z.route_left, 1.0);
}

struct CatData {
    std::size_t n = 0;
    std::vector<double> x0;
    std::vector<std::int32_t> cat;
    std::vector<double> y;
    std::vector<std::string> vocab;
};

// Levels 0..9 with effects; vocab holds 14 strings (10..13 never in training). `nan_rows`: every
// 13th row is missing.
CatData make_data(std::size_t n, bool nan_rows, std::uint64_t seed) {
    CatData d;
    d.n = n;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    for (int k = 0; k < 14; ++k) {
        d.vocab.push_back("lv" + std::to_string(k));
    }
    const double eff[10] = {2.0, -1.0, 0.5, 1.5, -2.0, 0.0, 1.0, -0.5, 2.5, -1.5};
    d.x0.resize(n);
    d.cat.resize(n);
    d.y.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        d.x0[i] = norm(rng);
        d.cat[i] = static_cast<std::int32_t>(rng() % 10U);
        if (nan_rows && i % 13U == 0U) {
            d.cat[i] = -1;
        }
        const double e = (d.cat[i] < 0) ? 3.0 : eff[d.cat[i]];
        d.y[i] = e + 0.8 * d.x0[i] + 0.3 * norm(rng);
    }
    return d;
}

miter::TrainResult fit(const CatData& d, miter::GrowPolicy grow, const char* route, int n_jobs = 1,
                       miter::Objective obj = miter::Objective::Regression) {
    const ScopedCatRoute env(route);
    const auto ds = miter::Dataset::fit_mixed(
        d.n, {miter::FeatureKind::Numeric, miter::FeatureKind::Categorical}, {"x0", "c"},
        {{d.x0.data(), nullptr, 1U}}, {{d.vocab, d.cat.data()}}, miter::DataConfig{});
    miter::Params params{};
    params.n_estimators = 25;
    params.learning_rate = 0.2;
    params.grow_policy = grow;
    params.max_depth = (grow == miter::GrowPolicy::Symmetric) ? 4 : -1;
    params.num_leaves = 12;
    params.early_stopping_rounds = 0;
    params.random_state = 5;
    params.max_ctr_complexity = 0; // CTR splits route by their prior; tested from Python
    params.n_jobs = n_jobs;
    std::vector<double> y = d.y;
    if (obj == miter::Objective::Binary) {
        for (double& v : y) {
            v = (v > 0.3) ? 1.0 : 0.0;
        }
    }
    return miter::fit_booster(ds, obj, y, {}, nullptr, {}, {}, params);
}

std::vector<double> predict(const miter::Model& model, const std::vector<double>& x0,
                            const std::vector<std::int32_t>& cat,
                            const std::vector<std::string>& vocab) {
    std::vector<double> out(x0.size() * model.n_outputs());
    miter::Evaluator::predict_raw_mixed(model, x0.size(), {{x0.data(), nullptr, 1U}},
                                        {{vocab, cat.data()}}, out.data());
    return out;
}

// Reference: the mixture by its definition over the full form, with codes of `cat` (one row).
double ref_value(const miter::Tree& t, std::uint32_t nid, double x0, std::uint8_t code,
                 const miter::Model& model) {
    const miter::Node& n = t.nodes[nid];
    if (n.kind == miter::NodeKind::Leaf) {
        return n.leaf_value;
    }
    if (n.kind == miter::NodeKind::Categorical) {
        const miter::CatRoute* r = t.cat_route(n);
        if (r != nullptr && miter::cat_bitset_test(r->absent, code)) {
            const double w = r->left_weight;
            return w * ref_value(t, n.left_child, x0, code, model) +
                   (1.0 - w) * ref_value(t, n.right_child, x0, code, model);
        }
        const bool left = miter::cat_bitset_test(t.cat_bitsets[n.cat_bitset_offset], code);
        return ref_value(t, left ? n.left_child : n.right_child, x0, code, model);
    }
    EXPECT_EQ(n.kind, miter::NodeKind::Axis) << "test data: axis and categorical splits only";
    const auto& q = model.quantizers[n.feature];
    const miter::Q16Quantizer quant{q.lo, q.scale, q.is_constant, q.knots};
    const std::uint16_t u = quant.encode_u16(x0);
    const bool left = (u == miter::kQ16NanCode) ? n.nan_go_left : (u < n.threshold_u16);
    return ref_value(t, left ? n.left_child : n.right_child, x0, code, model);
}

// The model's code of vocabulary entry `idx` of the categorical feature 1 (-1 = MISSING).
std::uint8_t code_of(const miter::Model& model, const std::vector<std::string>& vocab,
                     std::int32_t idx) {
    const auto& cats = model.cat_features[1].categories;
    if (idx < 0) {
        return static_cast<std::uint8_t>(cats.size() + 1U);
    }
    for (std::size_t k = 0; k < cats.size(); ++k) {
        if (cats[k] == vocab[static_cast<std::size_t>(idx)]) {
            return static_cast<std::uint8_t>(k);
        }
    }
    return static_cast<std::uint8_t>(cats.size());
}

double ref_predict(const miter::Model& model, double x0, std::uint8_t code) {
    double s = model.init_score;
    for (const miter::Tree& tree : model.trees) {
        const miter::Tree full = miter::expand_oblivious(tree);
        s += ref_value(full, 0U, x0, code, model);
    }
    return s;
}

class CatRouteTrained : public ::testing::TestWithParam<miter::GrowPolicy> {};

TEST_P(CatRouteTrained, TrainingUnchangedSeenRowsUnchangedAbsentRowsMixed) {
    const miter::GrowPolicy grow = GetParam();
    const CatData d = make_data(1500, /*nan_rows=*/false, 11);
    const auto off = fit(d, grow, nullptr);
    const auto on = fit(d, grow, "1");
    // Training unchanged: the same trees (format 3 has no routes) and training scores.
    EXPECT_EQ(miter::model_to_json(off.model, 3), miter::model_to_json(on.model, 3));
    ASSERT_EQ(off.final_train_scores.size(), on.final_train_scores.size());
    for (std::size_t i = 0; i < d.n; ++i) {
        EXPECT_EQ(bits(off.final_train_scores[i]), bits(on.final_train_scores[i]));
    }
    std::size_t n_routes = 0U;
    for (const miter::Tree& t : on.model.trees) {
        if (!t.cat_routes.empty()) {
            EXPECT_EQ(t.cat_routes.size(), t.cat_bitsets.size());
            ++n_routes;
        }
        for (const miter::CatRoute& r : t.cat_routes) {
            EXPECT_GE(r.left_weight, 0.0);
            EXPECT_LE(r.left_weight, 1.0);
        }
    }
    ASSERT_GT(n_routes, 0U);
    for (const miter::Tree& t : off.model.trees) {
        EXPECT_TRUE(t.cat_routes.empty());
    }

    // Test rows: every training level, the 4 unseen ones (OTHER) and NaN (MISSING, no rows in
    // training): (2) OTHER and (3) MISSING without training rows are absent everywhere.
    std::vector<double> x0;
    std::vector<std::int32_t> cat;
    for (int k = -1; k < 14; ++k) {
        for (const double x : {-1.3, 0.0, 0.7, 2.1}) {
            x0.push_back(x);
            cat.push_back(k);
        }
    }
    const auto p_off = predict(off.model, x0, cat, d.vocab);
    const auto p_on = predict(on.model, x0, cat, d.vocab);
    const std::size_t K = on.model.cat_features[1].categories.size();
    ASSERT_EQ(K, 10U);
    std::size_t differ = 0U;
    for (std::size_t i = 0; i < x0.size(); ++i) {
        const std::uint8_t code = code_of(on.model, d.vocab, cat[i]);
        const double ref = ref_predict(on.model, x0[i], code);
        EXPECT_EQ(bits(p_on[i]), bits(ref)) << "row " << i;
        if (grow == miter::GrowPolicy::Symmetric && cat[i] >= 0 && cat[i] < 10) {
            // A level with training rows is present at every level of a symmetric tree.
            EXPECT_EQ(bits(p_on[i]), bits(p_off[i])) << "row " << i;
        }
        differ += (bits(p_on[i]) != bits(p_off[i])) ? 1U : 0U;
    }
    EXPECT_GE(differ, 5U * 4U); // OTHER x 4 levels + MISSING

    // JSON: format 4 by default, round trip bit for bit; format 3 drops the routes.
    const std::string j4 = miter::model_to_json(on.model);
    EXPECT_NE(j4.find("\"format_version\": 4"), std::string::npos);
    EXPECT_NE(j4.find("absent_left"), std::string::npos);
    const miter::Model back = miter::model_from_json(j4);
    EXPECT_EQ(miter::model_to_json(back), j4);
    const auto p_back = predict(back, x0, cat, d.vocab);
    const miter::Model no_routes = miter::model_from_json(miter::model_to_json(on.model, 3));
    const auto p_nr = predict(no_routes, x0, cat, d.vocab);
    for (std::size_t i = 0; i < x0.size(); ++i) {
        EXPECT_EQ(bits(p_back[i]), bits(p_on[i]));
        EXPECT_EQ(bits(p_nr[i]), bits(p_off[i]));
    }
    // The full form (format 1) holds the routes on every node: back in the oblivious form.
    const miter::Model expanded = miter::expand_model_trees(on.model);
    const auto p_exp = predict(expanded, x0, cat, d.vocab);
    for (std::size_t i = 0; i < x0.size(); ++i) {
        EXPECT_EQ(bits(p_exp[i]), bits(p_on[i]));
    }
    if (grow == miter::GrowPolicy::Symmetric) {
        miter::Model compacted = expanded;
        EXPECT_EQ(miter::compact_model_trees(compacted), compacted.trees.size());
        EXPECT_EQ(miter::model_to_json(compacted), j4);
    }

    // lignum: every kernel path bit for bit with the evaluator, also chained ranges of rounds.
    for (const bool keep_oblivious : {false, true}) {
        for (const bool binned : {false, true}) {
            const lignum::Model lm = miter::to_lignum(on.model, 0, binned, 0, keep_oblivious);
            ASSERT_NE(lm.fractional, nullptr);
            std::vector<double> out(x0.size());
            miter::lignum_predict_raw(lm, on.model, x0.size(), {{x0.data(), nullptr, 1U}},
                                      {{d.vocab, cat.data()}}, out.data(), 2);
            for (std::size_t i = 0; i < x0.size(); ++i) {
                EXPECT_EQ(bits(out[i]), bits(p_on[i]))
                    << "row " << i << " keep_oblivious " << keep_oblivious << " binned " << binned;
            }
        }
    }
    const std::size_t half = on.model.n_rounds() / 2U;
    const lignum::Model first = miter::to_lignum(on.model, half, true, 0, true);
    const lignum::Model second = miter::to_lignum(on.model, on.model.n_rounds(), true, half, true);
    std::vector<double> chained(x0.size());
    miter::lignum_predict_raw(first, on.model, x0.size(), {{x0.data(), nullptr, 1U}},
                              {{d.vocab, cat.data()}}, chained.data(), 1);
    miter::lignum_predict_raw(second, on.model, x0.size(), {{x0.data(), nullptr, 1U}},
                              {{d.vocab, cat.data()}}, chained.data(), 1, /*from_out=*/true);
    for (std::size_t i = 0; i < x0.size(); ++i) {
        EXPECT_EQ(bits(chained[i]), bits(p_on[i])) << "row " << i;
    }
    // Not in lignum's binary format yet.
    const lignum::Model full = miter::to_lignum(on.model, 0, true, 0, false);
    EXPECT_THROW(full.save(::testing::TempDir() + "catroute.bin"), std::logic_error);
}

INSTANTIATE_TEST_SUITE_P(Grow, CatRouteTrained,
                         ::testing::Values(miter::GrowPolicy::Symmetric,
                                           miter::GrowPolicy::Leafwise));

// (3) MISSING with training rows keeps its learned side; (1) a level present in the tree but not in
// a leaf-wise node is absent there.
TEST(CatRouteTest, MissingLearnedAndNodeAbsence) {
    const CatData d = make_data(1500, /*nan_rows=*/true, 21);
    for (const auto grow : {miter::GrowPolicy::Symmetric, miter::GrowPolicy::Leafwise}) {
        const auto off = fit(d, grow, nullptr);
        const auto on = fit(d, grow, "h");
        const std::vector<double> x0 = {-1.0, 0.0, 1.0, 2.0};
        const std::vector<std::int32_t> nan_cat = {-1, -1, -1, -1};
        const auto p_off = predict(off.model, x0, nan_cat, d.vocab);
        const auto p_on = predict(on.model, x0, nan_cat, d.vocab);
        const std::size_t K = on.model.cat_features[1].categories.size();
        if (grow == miter::GrowPolicy::Symmetric) {
            // MISSING has training rows: present at every level, its learned side as before.
            for (std::size_t i = 0; i < x0.size(); ++i) {
                EXPECT_EQ(bits(p_on[i]), bits(p_off[i]));
            }
        }
        for (std::size_t i = 0; i < x0.size(); ++i) {
            EXPECT_EQ(bits(p_on[i]),
                      bits(ref_predict(on.model, x0[i], static_cast<std::uint8_t>(K + 1U))));
        }
    }
    // Leaf-wise: some categorical node misses a level that the tree's root saw.
    const auto on = fit(d, miter::GrowPolicy::Leafwise, "h");
    bool node_absent = false;
    const std::size_t K = on.model.cat_features[1].categories.size();
    for (const miter::Tree& t : on.model.trees) {
        for (const miter::Node& n : t.nodes) {
            if (const miter::CatRoute* r = t.cat_route(n)) {
                for (std::size_t c = 0; c < K; ++c) {
                    node_absent |= miter::cat_bitset_test(r->absent, static_cast<std::uint8_t>(c));
                }
            }
        }
    }
    EXPECT_TRUE(node_absent);
}

TEST(CatRouteTest, ThreadsAndObjectivesDeterministic) {
    const CatData d = make_data(30000, /*nan_rows=*/false, 31);
    for (const auto obj : {miter::Objective::Regression, miter::Objective::Binary}) {
        for (const auto grow : {miter::GrowPolicy::Symmetric, miter::GrowPolicy::Leafwise}) {
            const auto a = fit(d, grow, "1", 1, obj);
            auto b = fit(d, grow, "1", 4, obj);
            b.model.params.n_jobs = 1; // the stored setting; the trees and routes must agree
            EXPECT_EQ(miter::model_to_json(a.model), miter::model_to_json(b.model));
        }
    }
}

TEST(CatRouteTest, JsonRejectsBadRoutes) {
    const CatData d = make_data(600, false, 41);
    const auto on = fit(d, miter::GrowPolicy::Leafwise, "1");
    std::string j = miter::model_to_json(on.model);
    const std::size_t at = j.find("\"absent_left\": ");
    ASSERT_NE(at, std::string::npos);
    std::string bad = j;
    bad.insert(at + 15U, "1"); // "1<w>": above 1 (w > 0) or 10 (w = 0)
    EXPECT_THROW((void)miter::model_from_json(bad), std::runtime_error);
    std::string v3 = j;
    v3.replace(v3.find("\"format_version\": 4"), 19U, "\"format_version\": 3");
    EXPECT_THROW((void)miter::model_from_json(v3), std::runtime_error);
}

} // namespace
