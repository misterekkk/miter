// Shared multiclass rounds stored once: one vector tree per round (K leaf values per leaf)
// instead of K copies of the round's structure. The model must predict, rank features, export
// to lignum and save exactly as the same rounds expanded to K single-output trees (the format 1
// layout), and a format 1 file of a shared fit loads into the compact layout.
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/booster.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "model/lignum_bridge.hpp"
#include "model/lignum_export.hpp"
#include "model/oblivious.hpp"

namespace {

/// Sets the oblivious-form switch for a scope (tests run in both forms).
struct CompactSwitch {
    explicit CompactSwitch(bool on) { miter::set_compact_trees_override(on ? 1 : 0); }
    CompactSwitch(const CompactSwitch&) = delete;
    CompactSwitch& operator=(const CompactSwitch&) = delete;
    ~CompactSwitch() { miter::set_compact_trees_override(-1); }
};

constexpr std::size_t kN = 600U;
constexpr std::size_t kK = 5U;

struct Data {
    std::vector<double> num;
    std::vector<std::int32_t> cat;
    std::vector<double> y;
    std::vector<miter::NumericColumnView> num_views;
    std::vector<miter::CategoricalColumnView> cat_views;
};

Data make_data() {
    Data d;
    std::mt19937_64 rng(7);
    std::normal_distribution<double> norm(0.0, 1.0);
    d.num.resize(3U * kN);
    d.cat.resize(kN);
    d.y.resize(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        const std::size_t cls = (i * 7U + i / 3U) % kK;
        d.num[i] = (i % 17U == 0U) ? std::nan("") : static_cast<double>(cls) + norm(rng);
        d.num[kN + i] = norm(rng) - 0.5 * static_cast<double>(cls % 2U);
        d.num[2U * kN + i] = norm(rng);
        d.cat[i] = (i % 13U == 0U) ? -1 : static_cast<std::int32_t>((cls + i % 3U) % 8U);
        d.y[i] = static_cast<double>(cls);
    }
    d.num_views.resize(3U);
    for (std::size_t j = 0; j < 3U; ++j) {
        d.num_views[j].f64 = d.num.data() + j * kN;
        d.num_views[j].row_stride = 1U;
    }
    d.cat_views.resize(1U);
    d.cat_views[0].vocab = {"a", "b", "c", "d", "e", "f", "g", "h"};
    d.cat_views[0].indices = d.cat.data();
    return d;
}

miter::TrainResult fit_shared(const Data& d, bool early_stop) {
    const std::vector<miter::FeatureKind> kinds = {
        miter::FeatureKind::Numeric, miter::FeatureKind::Numeric, miter::FeatureKind::Numeric,
        miter::FeatureKind::Categorical};
    const std::vector<std::string> names = {"x0", "x1", "x2", "c0"};
    const auto ds = miter::Dataset::fit_mixed(kN, kinds, names, d.num_views, d.cat_views);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.multiclass_trees = miter::MulticlassTrees::Shared;
    prm.max_depth = 4;
    prm.learning_rate = 0.2;
    prm.n_estimators = early_stop ? 300 : 20;
    prm.random_state = 3U;
    prm.n_jobs = 1;
    // No CTRs on the 8-category feature (the default bound of 16 before CTRMC4): their ordered
    // training statistics make the training scores differ from a prediction on the training rows,
    // and their tables are shared by the K expanded class trees.
    prm.ctr_min_cardinality = 16;
    if (!early_stop) {
        prm.early_stopping_rounds = 0;
        return miter::fit_booster(ds, miter::Objective::Multiclass, d.y, {}, nullptr, {}, {}, prm);
    }
    prm.early_stopping_rounds = 5;
    // Valid set: the same rows with 40% of the labels redrawn, so the valid loss bottoms out
    // after some rounds (the fit stops early and truncates to the best round).
    std::vector<double> yv = d.y;
    std::mt19937_64 rng(11);
    for (std::size_t i = 0; i < kN; ++i) {
        if (i % 5U < 2U) {
            yv[i] = static_cast<double>(rng() % kK);
        }
    }
    const auto vds = ds.transform_mixed(kN, d.num_views, d.cat_views);
    return miter::fit_booster(ds, miter::Objective::Multiclass, d.y, {}, &vds, yv, {}, prm);
}

/// The same rounds as K single-output full trees each (the format 1 layout), from either form.
miter::Model expand(const miter::Model& m) {
    miter::Model out = m;
    out.trees.clear();
    for (const miter::Tree& stored : m.trees) {
        const miter::Tree t = miter::expand_oblivious(stored);
        const std::size_t first_leaf = t.nodes.size() - t.n_leaves;
        for (std::size_t k = 0; k < kK; ++k) {
            miter::Tree c = t;
            c.leaf_values.clear();
            for (std::size_t l = 0; l < t.n_leaves; ++l) {
                c.nodes[first_leaf + l].leaf_value = t.leaf_values[l * kK + k];
            }
            out.trees.push_back(std::move(c));
        }
    }
    return out;
}

std::vector<double> evaluate(const miter::Model& m, const Data& d, std::size_t num_iteration = 0) {
    std::vector<double> raw(kN * kK);
    miter::Evaluator::predict_raw_mixed(m, kN, d.num_views, d.cat_views, raw.data(), num_iteration,
                                        1);
    return raw;
}

std::vector<double> via_lignum(const miter::Model& m, const Data& d, std::size_t num_iteration = 0,
                               std::size_t first_round = 0) {
    const lignum::Model lm = miter::to_lignum(m, num_iteration, true, first_round);
    std::vector<double> raw(kN * kK);
    miter::lignum_predict_raw(lm, m, kN, d.num_views, d.cat_views, raw.data(), 1);
    return raw;
}

/// The model built and predicted in ranges of rounds, each range added to the previous output.
std::vector<double> via_lignum_ranges(const miter::Model& m, const Data& d, bool binned) {
    std::vector<double> raw(kN * kK);
    const std::size_t R = m.n_rounds();
    const std::size_t cuts[] = {0U, 1U, R / 2U, R};
    for (std::size_t p = 0; p + 1U < std::size(cuts); ++p) {
        const lignum::Model lm = miter::to_lignum(m, cuts[p + 1U], binned, cuts[p]);
        miter::lignum_predict_raw(lm, m, kN, d.num_views, d.cat_views, raw.data(), 1, p > 0U);
    }
    return raw;
}

void expect_bits(const std::vector<double>& a, const std::vector<double>& b, const char* what) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint64_t>(a[i]), std::bit_cast<std::uint64_t>(b[i]))
            << what << " at " << i;
    }
}

} // namespace

TEST(SharedRoundsTest, OneVectorTreePerRoundEqualsExpandedRounds) {
    const Data d = make_data();
    for (const bool early_stop : {false, true}) {
        for (const bool compact : {true, false}) {
            SCOPED_TRACE(compact ? "oblivious trees" : "full trees");
            const CompactSwitch sw(compact);
            const auto res = fit_shared(d, early_stop);
            const miter::Model& m = res.model;
            ASSERT_TRUE(m.shared_rounds());
            ASSERT_EQ(m.trees.size(), m.best_iteration);
            ASSERT_EQ(m.n_rounds(), m.best_iteration);
            if (early_stop) {
                EXPECT_LT(m.best_iteration, 300U);
            }
            ASSERT_GE(m.best_iteration, 4U);
            for (const miter::Tree& t : m.trees) {
                ASSERT_EQ(t.leaf_values.size(), static_cast<std::size_t>(t.n_leaves) * kK);
            }
            const miter::Model ex = expand(m);
            ASSERT_FALSE(ex.shared_rounds());
            ASSERT_EQ(ex.n_rounds(), m.n_rounds());

            // Evaluator: the training scores, the expanded model, iteration prefixes.
            const auto raw = evaluate(m, d);
            if (!early_stop) {
                expect_bits(raw, res.final_train_scores, "train scores");
            }
            expect_bits(raw, evaluate(ex, d), "expanded");
            for (const std::size_t it : {std::size_t{1}, std::size_t{3}}) {
                expect_bits(evaluate(m, d, it), evaluate(ex, d, it), "prefix");
            }

            // Importances: a vector tree counts as its K class trees.
            EXPECT_EQ(m.feature_importances_split(), ex.feature_importances_split());
            const auto g1 = m.feature_importances_gain();
            const auto g2 = ex.feature_importances_gain();
            expect_bits(g1, g2, "gain");

            // lignum: whole model, a prefix, and a range of rounds; the export counts rounds.
            expect_bits(via_lignum(m, d), raw, "lignum");
            expect_bits(via_lignum(m, d, 3), evaluate(m, d, 3), "lignum prefix");
            expect_bits(via_lignum(m, d, 0, 2), via_lignum(ex, d, 0, 2), "lignum range");
            // Ranges chained through predict_raw_from: the whole model, bit for bit (vector trees
            // and per-class trees; binned and direct kernels).
            for (const bool binned : {true, false}) {
                expect_bits(via_lignum_ranges(m, d, binned), raw, "lignum ranges");
                expect_bits(via_lignum_ranges(ex, d, binned), raw,
                            "lignum ranges, per-class layout");
            }
            const auto rf = miter::export_raw_forest(m);
            EXPECT_EQ(rf.trees.size(), m.n_rounds());
            EXPECT_EQ(rf.tree_outputs.front(), miter::kRawTreeOutputAll);
            EXPECT_EQ(miter::export_raw_forest(ex).trees.size(), m.n_rounds() * kK);
            for (const miter::Tree& t : m.trees) {
                EXPECT_EQ(t.oblivious, compact);
            }
        }
    }
}

TEST(SharedRoundsTest, JsonFormat2RoundtripAndFormat1Compacts) {
    const Data d = make_data();
    for (const bool compact : {true, false}) {
        SCOPED_TRACE(compact ? "oblivious trees" : "full trees");
        const CompactSwitch sw(compact);
        const miter::Model m = fit_shared(d, false).model;
        const std::string json = miter::model_to_json(m);
        EXPECT_NE(json.find(compact ? "\"format_version\": 3" : "\"format_version\": 2"),
                  std::string::npos);
        EXPECT_EQ(miter::model_to_json(m, 2), miter::model_to_json(miter::expand_model_trees(m)));
        const miter::Model loaded = miter::model_from_json(json);
        EXPECT_EQ(miter::model_to_json(loaded), json);
        expect_bits(evaluate(loaded, d), evaluate(m, d), "loaded");

        // A shared fit saved by an older miter: K copies per round, format 1.
        const miter::Model ex = expand(m);
        const std::string json1 = miter::model_to_json(ex);
        EXPECT_NE(json1.find("\"format_version\": 1"), std::string::npos);
        EXPECT_GT(json1.size(), 3U * json.size());
        const miter::Model compacted = miter::model_from_json(json1);
        EXPECT_TRUE(compacted.shared_rounds());
        EXPECT_EQ(miter::model_to_json(compacted), json);

        // per_class fits keep their layout even when the structures happen to match.
        miter::Model pc = ex;
        pc.params.multiclass_trees = miter::MulticlassTrees::PerClass;
        const miter::Model pc_loaded = miter::model_from_json(miter::model_to_json(pc));
        EXPECT_FALSE(pc_loaded.shared_rounds());
        EXPECT_EQ(pc_loaded.trees.size(), ex.trees.size());
    }
}

TEST(SharedRoundsTest, JsonRejectsInvalidVectorTrees) {
    const Data d = make_data();
    // Format 2 vector trees in the full form (the oblivious form is checked in test_oblivious).
    const miter::Model m = miter::expand_model_trees(fit_shared(d, false).model);
    const std::string json = miter::model_to_json(m);
    auto replace_first = [](std::string s, const std::string& from, const std::string& to) {
        const auto pos = s.find(from);
        EXPECT_NE(pos, std::string::npos) << from;
        return s.replace(pos, from.size(), to);
    };

    // leaf_values in a format 1 file
    EXPECT_THROW(miter::model_from_json(
                     replace_first(json, "\"format_version\": 2", "\"format_version\": 1")),
                 std::runtime_error);
    // one value too many
    EXPECT_THROW(miter::model_from_json(
                     replace_first(json, "\"leaf_values\": [", "\"leaf_values\": [0.5, ")),
                 std::runtime_error);
    // not finite
    EXPECT_THROW(miter::model_from_json(
                     replace_first(json, "\"leaf_values\": [", "\"leaf_values\": [1e999, ")),
                 std::runtime_error);
    // a vector tree in a model that is not multiclass
    miter::Model bin = m;
    bin.objective = miter::Objective::Binary;
    bin.n_classes = 1U;
    bin.init_scores.clear();
    EXPECT_THROW(miter::model_from_json(miter::model_to_json(bin)), std::runtime_error);
    // vector and single-output trees mixed
    miter::Model mixed = m;
    mixed.trees.push_back(expand(m).trees.front());
    EXPECT_THROW(miter::model_from_json(miter::model_to_json(mixed)), std::runtime_error);
    // leaves not last (vector trees index leaves by position): root -> leaf 1 | split 2 -> 3, 4
    miter::Model unordered = m;
    miter::Tree t;
    t.nodes.resize(5U);
    for (const std::uint32_t s : {0U, 2U}) {
        t.nodes[s].kind = miter::NodeKind::Axis;
        t.nodes[s].feature = 1U;
        t.nodes[s].threshold_u16 = 30000U;
        t.nodes[s].left_child = s + 1U;
        t.nodes[s].right_child = s + 2U;
    }
    t.n_leaves = 3U;
    t.leaf_values.assign(3U * kK, 0.01);
    unordered.trees.front() = t;
    EXPECT_THROW(miter::model_from_json(miter::model_to_json(unordered)), std::runtime_error);
    // the same tree with its leaves last loads
    std::swap(t.nodes[1], t.nodes[2]);
    t.nodes[0].left_child = 2U;
    t.nodes[0].right_child = 1U;
    t.nodes[1].left_child = 3U;
    t.nodes[1].right_child = 4U;
    unordered.trees.front() = t;
    EXPECT_NO_THROW(miter::model_from_json(miter::model_to_json(unordered)));

    // empty leaf_values on format-2 object (present as []) or short leaf_values
    EXPECT_THROW(miter::model_from_json(replace_first(json, "\"leaf_values\": [",
                                                      "\"leaf_values\": [], \"x_drop\": [")),
                 std::runtime_error);
    {
        const std::string needle = "\"leaf_values\": [";
        const auto pos = json.find(needle);
        ASSERT_NE(pos, std::string::npos);
        const auto comma = json.find(',', pos + needle.size());
        ASSERT_NE(comma, std::string::npos);
        std::string short_lv = json;
        short_lv.erase(pos + needle.size(), comma - (pos + needle.size()) + 1U);
        EXPECT_THROW(miter::model_from_json(short_lv), std::runtime_error);
    }
    // best_iteration exceeding n_rounds() is rejected cleanly (guards overflow in importances)
    EXPECT_THROW(miter::model_from_json(
                     replace_first(json, "\"best_iteration\": " + std::to_string(m.best_iteration),
                                   "\"best_iteration\": 999999999")),
                 std::runtime_error);
}

TEST(SharedRoundsTest, Format1PreservesK3AutoDifferentGainsAndCompactsGenuineShared) {
    // 1. Repro #3: K=3 multiclass_trees=Auto with matching split structures and different gains.
    {
        miter::Model m;
        m.objective = miter::Objective::Multiclass;
        m.n_classes = 3U;
        m.init_scores = {0.0, 0.0, 0.0};
        m.n_features = 2U;
        m.best_iteration = 1U;
        m.feature_names = {"f0", "f1"};
        m.feature_kinds = {0U, 0U};
        m.quantizers = {{0.0, 1.0, false, {}}, {0.0, 1.0, false, {}}};
        m.cat_features.resize(2U);
        m.params.grow_policy = miter::GrowPolicy::Symmetric;
        m.params.multiclass_trees = miter::MulticlassTrees::Auto;
        m.params.bagging_fraction = 1.0;

        for (std::size_t k = 0; k < 3U; ++k) {
            miter::Tree tr;
            tr.n_leaves = 2U;
            tr.nodes.resize(3U);
            tr.nodes[0].kind = miter::NodeKind::Axis;
            tr.nodes[0].feature = 0U;
            tr.nodes[0].threshold_u16 = 32768U;
            tr.nodes[0].left_child = 1U;
            tr.nodes[0].right_child = 2U;
            tr.nodes[0].split_gain = 10.0 * static_cast<double>(k + 1U);
            tr.nodes[1].leaf_value = -0.1 * static_cast<double>(k + 1U);
            tr.nodes[2].leaf_value = 0.2 * static_cast<double>(k + 1U);
            m.trees.push_back(std::move(tr));
        }

        const std::vector<double> gains_before = m.feature_importances_gain();
        const std::string json1 = miter::model_to_json(m);
        EXPECT_NE(json1.find("\"format_version\": 1"), std::string::npos);
        const miter::Model loaded = miter::model_from_json(json1);
        EXPECT_FALSE(loaded.shared_rounds());
        EXPECT_EQ(loaded.trees.size(), 3U);
        expect_bits(loaded.feature_importances_gain(), gains_before, "K=3 auto split_gain");
    }

    // 2. Genuine shared format-1 (K=5, symmetric, equal split_gain) compacts both with and
    // without the "multiclass_trees" field, with bitwise-equal importances before and after.
    {
        const Data d = make_data();
        const miter::Model m = fit_shared(d, false).model;
        const miter::Model ex = expand(m);
        const std::vector<std::uint64_t> splits_before = ex.feature_importances_split();
        const std::vector<double> gains_before = ex.feature_importances_gain();
        const std::string json1_shared = miter::model_to_json(ex);
        EXPECT_NE(json1_shared.find("\"multiclass_trees\": \"shared\""), std::string::npos);

        miter::Model ex_auto = ex;
        ex_auto.params.multiclass_trees = miter::MulticlassTrees::Auto;
        const std::string json1_no_mt = miter::model_to_json(ex_auto);
        EXPECT_EQ(json1_no_mt.find("\"multiclass_trees\""), std::string::npos);

        for (const std::string* s :
             std::initializer_list<const std::string*>{&json1_shared, &json1_no_mt}) {
            const miter::Model loaded = miter::model_from_json(*s);
            ASSERT_TRUE(loaded.shared_rounds());
            EXPECT_EQ(loaded.trees.size(), m.trees.size());
            EXPECT_EQ(loaded.feature_importances_split(), splits_before);
            expect_bits(loaded.feature_importances_gain(), gains_before, "genuine format-1 gains");
        }
    }
}

TEST(SharedRoundsTest, DepthZeroCtrEarlyStopAndNumericViews) {
    // 1. Depth-0 vector tree matches expanded format across evaluator, lignum, and JSON roundtrip.
    {
        miter::Model m;
        m.objective = miter::Objective::Multiclass;
        m.n_classes = kK;
        m.init_scores = {0.1, -0.2, 0.3, -0.4, 0.0};
        m.n_features = 2U;
        m.best_iteration = 1U;
        m.feature_names = {"x0", "x1"};
        m.feature_kinds = {0U, 0U};
        m.quantizers = {{0.0, 1.0, false, {}}, {0.0, 1.0, false, {}}};
        m.cat_features.resize(2U);
        m.params.grow_policy = miter::GrowPolicy::Symmetric;
        m.params.multiclass_trees = miter::MulticlassTrees::Shared;

        miter::Tree d0;
        d0.n_leaves = 1U;
        d0.nodes.resize(1U);
        d0.leaf_values = {0.5, -0.5, 0.25, -0.25, 0.125};
        m.trees.push_back(std::move(d0));

        const miter::Model ex = expand(m);
        std::mt19937_64 rng(99);
        std::vector<double> X(2U * 40U);
        for (double& x : X)
            x = std::normal_distribution<double>(0.0, 1.0)(rng);
        std::vector<miter::NumericColumnView> views(2U);
        views[0] = miter::NumericColumnView{X.data(), nullptr, 1U};
        views[1] = miter::NumericColumnView{X.data() + 40U, nullptr, 1U};

        std::vector<double> want(40U * kK), got(40U * kK), got_l(40U * kK);
        miter::Evaluator::predict_raw_views(ex, 40U, views, want.data(), 0U, 1);
        miter::Evaluator::predict_raw_views(m, 40U, views, got.data(), 0U, 2);
        expect_bits(got, want, "depth-0 predict_raw_views");

        const lignum::Model lm = miter::to_lignum(m, 0U, true);
        miter::lignum_predict_raw(lm, m, 40U, views, {}, got_l.data(), 2);
        expect_bits(got_l, want, "depth-0 lignum");

        const miter::Model reloaded = miter::model_from_json(miter::model_to_json(m));
        std::fill(got.begin(), got.end(), 0.0);
        miter::Evaluator::predict_raw_views(reloaded, 40U, views, got.data(), 0U, 1);
        expect_bits(got, want, "depth-0 json roundtrip");
    }

    // 2. CTR + early stopping + n_jobs=2 on shared multiclass fit.
    const Data d = make_data();
    const auto ds =
        miter::Dataset::fit_mixed(kN,
                                  {miter::FeatureKind::Numeric, miter::FeatureKind::Numeric,
                                   miter::FeatureKind::Numeric, miter::FeatureKind::Categorical},
                                  {"x0", "x1", "x2", "c0"}, d.num_views, d.cat_views);
    std::vector<double> yv = d.y;
    std::mt19937_64 rng(17);
    for (std::size_t i = 0; i < kN; ++i) {
        if (i % 5U < 2U)
            yv[i] = static_cast<double>(rng() % kK);
    }
    const auto vds = ds.transform_mixed(kN, d.num_views, d.cat_views);
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.multiclass_trees = miter::MulticlassTrees::Shared;
    prm.max_depth = 3;
    prm.max_ctr_complexity = 1;
    prm.ctr_min_cardinality = 0;
    prm.ctr_combo_min_rows = 0;
    prm.early_stopping_rounds = 4;
    prm.n_estimators = 60;
    prm.random_state = 5U;
    prm.n_jobs = 2;

    const auto res =
        miter::fit_booster(ds, miter::Objective::Multiclass, d.y, {}, &vds, yv, {}, prm);
    const miter::Model& m = res.model;
    ASSERT_TRUE(m.shared_rounds());
    const miter::Model ex = expand(m);
    expect_bits(evaluate(m, d), evaluate(ex, d), "CTR shared evaluator vs expanded");
    expect_bits(via_lignum(m, d), evaluate(ex, d), "CTR shared lignum vs expanded");
}
