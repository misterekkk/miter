// Symmetric trees stored in the oblivious form (Tree::oblivious: one split per level and a leaf
// table). Training, predictions (evaluator and lignum), importances and the JSON of the model
// expanded back to the full form must equal a fit that stores full trees, bit for bit.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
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
#include "model/lignum_bridge.hpp"
#include "model/lignum_export.hpp"
#include "model/oblivious.hpp"

namespace {

constexpr std::size_t kN = 1200U;
constexpr std::size_t kNumCols = 5U;

/// Restores the environment-driven switch when a test ends.
struct CompactSwitch {
    explicit CompactSwitch(bool on) { miter::set_compact_trees_override(on ? 1 : 0); }
    CompactSwitch(const CompactSwitch&) = delete;
    CompactSwitch& operator=(const CompactSwitch&) = delete;
    ~CompactSwitch() { miter::set_compact_trees_override(-1); }
};

struct Data {
    std::vector<double> num;
    std::vector<std::int32_t> cat_small; // 8 categories: K1 splits
    std::vector<std::int32_t> cat_big;   // 40 categories: CTR splits
    std::vector<double> z;               // latent score
    std::vector<miter::NumericColumnView> num_views;
    std::vector<miter::CategoricalColumnView> cat_views;
};

Data make_data(std::uint64_t seed) {
    Data d;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    d.num.resize(kNumCols * kN);
    d.cat_small.resize(kN);
    d.cat_big.resize(kN);
    d.z.resize(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kNumCols; ++j) {
            d.num[j * kN + i] = norm(rng);
        }
        d.cat_small[i] = (i % 23U == 0U) ? -1 : static_cast<std::int32_t>(rng() % 8U);
        d.cat_big[i] = static_cast<std::int32_t>(rng() % 40U);
        const double x0 = d.num[i];
        const double x1 = d.num[kN + i];
        const double x2 = d.num[2U * kN + i];
        d.z[i] = x0 + x1 - 0.7 * x2 + 0.5 * x0 * x1 +
                 0.6 * static_cast<double>(d.cat_small[i] % 3) +
                 0.08 * static_cast<double>(d.cat_big[i] % 7) + 0.4 * norm(rng);
        if (i % 19U == 0U) {
            d.num[kN + i] = std::nan("");
        }
    }
    d.num_views.resize(kNumCols);
    for (std::size_t j = 0; j < kNumCols; ++j) {
        d.num_views[j].f64 = d.num.data() + j * kN;
        d.num_views[j].row_stride = 1U;
    }
    d.cat_views.resize(2U);
    d.cat_views[0].vocab = {"a", "b", "c", "d", "e", "f", "g", "h"};
    d.cat_views[0].indices = d.cat_small.data();
    for (int c = 0; c < 40; ++c) {
        d.cat_views[1].vocab.push_back("v" + std::to_string(c));
    }
    d.cat_views[1].indices = d.cat_big.data();
    return d;
}

std::vector<double> labels(const Data& d, miter::Objective obj, std::size_t K) {
    std::vector<double> sorted = d.z;
    std::sort(sorted.begin(), sorted.end());
    std::vector<double> y(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        if (obj == miter::Objective::Regression) {
            y[i] = d.z[i];
        } else {
            const std::size_t classes = (obj == miter::Objective::Binary) ? 2U : K;
            std::size_t c = 0;
            while (c + 1U < classes && d.z[i] > sorted[(c + 1U) * kN / classes]) {
                ++c;
            }
            y[i] = static_cast<double>(c);
        }
    }
    return y;
}

struct Config {
    miter::Objective obj = miter::Objective::Binary;
    std::size_t K = 1U;
    miter::MulticlassTrees mc = miter::MulticlassTrees::Auto;
    int depth = 6;
    int k_proj = 0;
    double bagging = 1.0;
    int n_jobs = 1;
    bool early_stop = false;
    int rounds = 12;
};

std::string describe(const Config& c) {
    return "obj=" + std::to_string(static_cast<int>(c.obj)) + " K=" + std::to_string(c.K) +
           " mc=" + std::to_string(static_cast<int>(c.mc)) + " depth=" + std::to_string(c.depth) +
           " k_proj=" + std::to_string(c.k_proj) + " bagging=" + std::to_string(c.bagging) +
           " n_jobs=" + std::to_string(c.n_jobs) + " es=" + std::to_string(c.early_stop);
}

miter::TrainResult fit(const Data& d, const Config& c, bool compact) {
    const CompactSwitch sw(compact);
    std::vector<miter::FeatureKind> kinds(kNumCols, miter::FeatureKind::Numeric);
    kinds.push_back(miter::FeatureKind::Categorical);
    kinds.push_back(miter::FeatureKind::Categorical);
    const std::vector<std::string> names = {"x0", "x1", "x2", "x3", "x4", "cs", "cb"};
    const auto ds = miter::Dataset::fit_mixed(kN, kinds, names, d.num_views, d.cat_views);
    miter::Params prm{};
    prm.record_train_loss = true; // compared bit for bit below
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.multiclass_trees = c.mc;
    prm.max_depth = c.depth;
    prm.min_data_in_leaf = 1;
    prm.lambda_l2 = 3.0;
    prm.m_mult = 4;
    prm.k_proj = c.k_proj;
    prm.learning_rate = 0.3;
    prm.n_estimators = c.early_stop ? 200 : c.rounds;
    prm.random_state = 5U;
    prm.n_jobs = c.n_jobs;
    prm.bagging_fraction = c.bagging;
    const std::vector<double> y = labels(d, c.obj, c.K);
    if (!c.early_stop) {
        prm.early_stopping_rounds = 0;
        return miter::fit_booster(ds, c.obj, y, {}, nullptr, {}, {}, prm);
    }
    // Valid set: the training rows with every third label redrawn.
    prm.early_stopping_rounds = 4;
    std::vector<double> yv = y;
    std::mt19937_64 rng(17);
    for (std::size_t i = 0; i < kN; i += 3U) {
        yv[i] = (c.obj == miter::Objective::Regression)
                    ? yv[i] + 3.0 * std::sin(yv[i] * 7.0)
                    : static_cast<double>(rng() % std::max<std::size_t>(c.K, 2U));
    }
    const auto vds = ds.transform_mixed(kN, d.num_views, d.cat_views);
    return miter::fit_booster(ds, c.obj, y, {}, &vds, yv, {}, prm);
}

std::size_t width(const miter::Model& m) {
    return m.n_outputs();
}

std::vector<double> evaluate(const miter::Model& m, const Data& d, std::size_t num_iteration,
                             int n_jobs = 1) {
    std::vector<double> raw(kN * width(m));
    miter::Evaluator::predict_raw_mixed(m, kN, d.num_views, d.cat_views, raw.data(), num_iteration,
                                        n_jobs);
    return raw;
}

std::vector<double> via_lignum(const miter::Model& m, const Data& d, std::size_t num_iteration,
                               bool binned, std::size_t first_round = 0,
                               bool keep_oblivious = false) {
    const lignum::Model lm =
        miter::to_lignum(m, num_iteration, binned, first_round, keep_oblivious);
    // Oblivious trees build lignum's symmetric kernel directly when every exported tree is
    // oblivious and one is at least 2 deep (lignum's conditions for its symmetric kernel).
    bool all_oblivious = true;
    std::size_t deepest = 0;
    for (const miter::Tree& t : m.trees) {
        all_oblivious = all_oblivious && t.oblivious;
        deepest = std::max(deepest, t.oblivious ? t.depth() : 0U);
    }
    EXPECT_EQ(lm.symmetric_only, keep_oblivious && binned && all_oblivious && deepest >= 2U);
    std::vector<double> raw(kN * width(m));
    miter::lignum_predict_raw(lm, m, kN, d.num_views, d.cat_views, raw.data(), 1);
    return raw;
}

void expect_bits(const std::vector<double>& a, const std::vector<double>& b,
                 const std::string& what) {
    ASSERT_EQ(a.size(), b.size()) << what;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint64_t>(a[i]), std::bit_cast<std::uint64_t>(b[i]))
            << what << " at " << i;
    }
}

/// Split kinds seen in the oblivious trees (k > 3 oblique counted as kind 5).
std::set<int> split_kinds(const miter::Model& m) {
    std::set<int> kinds;
    for (const miter::Tree& t : m.trees) {
        for (const miter::Node& n : t.nodes) {
            const bool overflow = n.kind == miter::NodeKind::Oblique && n.oblique_k > 3U;
            kinds.insert(overflow ? 5 : static_cast<int>(n.kind));
        }
    }
    return kinds;
}

/// Everything a compact fit must share with a full fit of the same configuration.
void check_config(const Data& d, const Config& c, std::set<int>* kinds_seen) {
    SCOPED_TRACE(describe(c));
    const miter::TrainResult full = fit(d, c, false);
    const miter::TrainResult comp = fit(d, c, true);
    const miter::Model& a = full.model;
    const miter::Model& b = comp.model;
    for (const miter::Tree& t : a.trees) {
        ASSERT_FALSE(t.oblivious);
    }
    for (const miter::Tree& t : b.trees) {
        ASSERT_TRUE(t.oblivious);
        ASSERT_LE(t.depth(), 8U);
        ASSERT_EQ(t.n_leaves, 1U << t.depth());
    }
    if (kinds_seen != nullptr) {
        const auto k = split_kinds(b);
        kinds_seen->insert(k.begin(), k.end());
    }
    // Training: losses, best iteration, scores and the whole model (CTR tables, gains, splits).
    expect_bits(comp.train_loss, full.train_loss, "train loss");
    expect_bits(comp.valid_loss, full.valid_loss, "valid loss");
    expect_bits(comp.final_train_scores, full.final_train_scores, "train scores");
    ASSERT_EQ(b.best_iteration, a.best_iteration);
    ASSERT_EQ(b.n_rounds(), a.n_rounds());
    ASSERT_EQ(b.trees.size(), a.trees.size());
    ASSERT_EQ(b.shared_rounds(), a.shared_rounds());
    const std::string json_a = miter::model_to_json(a);
    ASSERT_EQ(miter::model_to_json(miter::expand_model_trees(b)), json_a);
    // Importances.
    EXPECT_EQ(b.feature_importances_split(), a.feature_importances_split());
    expect_bits(b.feature_importances_gain(), a.feature_importances_gain(), "gain importance");
    // Evaluator: the whole model and prefixes of rounds, 1 and 4 threads.
    const std::size_t R = b.n_rounds();
    const std::vector<double> raw = evaluate(a, d, 0);
    for (const std::size_t it : {std::size_t{0}, std::size_t{1}, R / 2U, R}) {
        expect_bits(evaluate(b, d, it), evaluate(a, d, it), "evaluator prefix");
    }
    expect_bits(evaluate(b, d, 0, 4), raw, "evaluator 4 threads");
    // lignum (binned and direct kernels), a prefix and a range of rounds. Oblique splits with
    // k > 3 are not exported (miter predicts such models itself): both forms refuse them.
    if (split_kinds(b).count(5) == 1U) {
        EXPECT_THROW(miter::export_raw_forest(a), std::invalid_argument);
        EXPECT_THROW(miter::export_raw_forest(b), std::invalid_argument);
    } else {
        for (const bool keep : {false, true}) {
            const std::string form = keep ? " (oblivious trees)" : "";
            for (const bool binned : {true, false}) {
                expect_bits(via_lignum(b, d, 0, binned, 0, keep), raw, "lignum" + form);
            }
            expect_bits(via_lignum(b, d, R / 2U, true, 0, keep), evaluate(a, d, R / 2U),
                        "lignum prefix" + form);
            if (R >= 2U) {
                expect_bits(via_lignum(b, d, 0, true, 1, keep), via_lignum(a, d, 0, true, 1),
                            "lignum range" + form);
            }
        }
    }
    // JSON: format 3 round trip; the full-form file loads compact with the switch on, and with the
    // opt-out every file loads in the full form. Formats 1 / 2 on request: the full fit's file.
    const std::string json_b = miter::model_to_json(b);
    EXPECT_NE(json_b.find("\"format_version\": 3"), std::string::npos);
    EXPECT_EQ(json_a.find("\"format_version\": 3"), std::string::npos);
    EXPECT_LT(json_b.size(), json_a.size());
    const int legacy = a.shared_rounds() ? 2 : 1;
    EXPECT_EQ(miter::model_to_json(b, legacy), json_a);
    EXPECT_EQ(miter::model_to_json(b, 3), json_b);
    {
        const CompactSwitch off(false);
        const miter::Model lb = miter::model_from_json(json_b);
        EXPECT_EQ(miter::model_to_json(lb), json_a);
        expect_bits(evaluate(lb, d, 0), raw, "format 3 loaded full");
        EXPECT_EQ(miter::model_to_json(miter::model_from_json(json_a)), json_a);
    }
    {
        const CompactSwitch on(true);
        const miter::Model la = miter::model_from_json(json_a);
        EXPECT_EQ(miter::model_to_json(la), json_b);
        expect_bits(evaluate(la, d, 0), raw, "full form loaded compact");
        const miter::Model lb = miter::model_from_json(json_b);
        EXPECT_EQ(miter::model_to_json(lb), json_b);
        expect_bits(evaluate(lb, d, 0), raw, "format 3 loaded");
    }
}

} // namespace

TEST(ObliviousTest, CompactFitEqualsFullFitEverySplitKind) {
    const Data d = make_data(3);
    std::set<int> kinds;
    std::vector<Config> configs;
    for (int depth = 1; depth <= 8; ++depth) {
        Config c;
        c.depth = depth;
        configs.push_back(c);
    }
    for (const int depth : {9, 10}) { // symmetric trees are at most 8 deep
        Config c;
        c.depth = depth;
        EXPECT_THROW(fit(d, c, true), std::invalid_argument);
    }
    {
        Config c;
        c.k_proj = 5; // oblique splits with k > 3 (overflow weights)
        configs.push_back(c);
        c.obj = miter::Objective::Regression;
        c.k_proj = 0;
        c.bagging = 0.7; // out-of-bag rows scored by the tree during training
        configs.push_back(c);
        c.bagging = 1.0;
        c.early_stop = true; // truncation to the best round and pruned CTR tables
        configs.push_back(c);
    }
    for (const auto& c : configs) {
        check_config(d, c, &kinds);
        if (HasFatalFailure()) {
            return;
        }
    }
    for (const int k :
         {static_cast<int>(miter::NodeKind::Axis), static_cast<int>(miter::NodeKind::Categorical),
          static_cast<int>(miter::NodeKind::Ctr), static_cast<int>(miter::NodeKind::Oblique), 5}) {
        EXPECT_TRUE(kinds.count(k) == 1U) << "split kind " << k << " never chosen";
    }
}

TEST(ObliviousTest, CompactFitEqualsFullFitMulticlass) {
    const Data d = make_data(4);
    std::vector<Config> configs;
    Config c;
    c.obj = miter::Objective::Multiclass;
    c.K = 3U;
    c.mc = miter::MulticlassTrees::PerClass;
    configs.push_back(c);
    c.depth = 2;
    configs.push_back(c);
    c.depth = 6;
    c.K = 5U;
    c.mc = miter::MulticlassTrees::Shared;
    configs.push_back(c);
    c.depth = 8;
    c.K = 11U;
    configs.push_back(c);
    c.depth = 4;
    c.early_stop = true;
    configs.push_back(c);
    c.K = 3U;
    c.mc = miter::MulticlassTrees::PerClass;
    configs.push_back(c);
    for (const auto& cfg : configs) {
        check_config(d, cfg, nullptr);
        if (HasFatalFailure()) {
            return;
        }
    }
}

TEST(ObliviousTest, OneAndFourThreadsGiveTheSameModel) {
    const Data d = make_data(5);
    for (const miter::Objective obj : {miter::Objective::Binary, miter::Objective::Multiclass}) {
        Config c;
        c.obj = obj;
        c.K = 5U;
        c.mc = miter::MulticlassTrees::Shared;
        c.depth = 7;
        const std::string one = miter::model_to_json(fit(d, c, true).model);
        c.n_jobs = 4;
        check_config(d, c, nullptr);
        miter::Model four = fit(d, c, true).model;
        four.params.n_jobs = 1; // the only difference allowed: the parameter itself
        EXPECT_EQ(miter::model_to_json(four), one);
    }
}

TEST(ObliviousTest, ExpandAndCompactAreInverse) {
    const Data d = make_data(6);
    Config c;
    c.k_proj = 5;
    const miter::Model full = fit(d, c, false).model;
    for (const miter::Tree& t : full.trees) {
        miter::Tree o;
        ASSERT_TRUE(miter::to_oblivious(t, o));
        ASSERT_TRUE(o.oblivious);
        const miter::Tree back = miter::expand_oblivious(o);
        miter::Model one = full;
        one.trees = {back};
        miter::Model ref = full;
        ref.trees = {t};
        EXPECT_EQ(miter::model_to_json(one), miter::model_to_json(ref));
    }
    // A loaded full tree holds one category set / weight list per node: still compacted.
    miter::Model loaded;
    {
        const CompactSwitch off(false);
        loaded = miter::model_from_json(miter::model_to_json(full));
    }
    EXPECT_EQ(miter::compact_model_trees(loaded), full.trees.size());
    {
        const CompactSwitch on(true);
        EXPECT_EQ(miter::model_to_json(loaded),
                  miter::model_to_json(miter::model_from_json(miter::model_to_json(full))));
    }
}

TEST(ObliviousTest, TreesThatAreNotObliviousStayFull) {
    const Data d = make_data(7);
    Config c;
    c.depth = 3;
    const miter::Model full = fit(d, c, false).model;
    const miter::Tree& t = full.trees.front();
    ASSERT_EQ(t.n_leaves, 8U);
    miter::Tree o;
    // One node of a level with another threshold or kind, a gain on a level's second node, a
    // child link elsewhere, a leaf with a split field set: not what training writes.
    {
        miter::Tree x = t;
        x.nodes[2].threshold_u16 = static_cast<std::uint16_t>(x.nodes[2].threshold_u16 + 1U);
        x.nodes[2].threshold_i32 += 1;
        x.nodes[2].ctr_threshold += 1.0F;
        x.nodes[2].feature += 1U;
        EXPECT_FALSE(miter::to_oblivious(x, o));
    }
    {
        miter::Tree x = t;
        x.nodes[2].split_gain = 1.0;
        EXPECT_FALSE(miter::to_oblivious(x, o));
    }
    {
        miter::Tree x = t;
        std::swap(x.nodes[1].left_child, x.nodes[1].right_child);
        EXPECT_FALSE(miter::to_oblivious(x, o));
    }
    {
        miter::Tree x = t;
        x.nodes.back().feature = 1U;
        EXPECT_FALSE(miter::to_oblivious(x, o));
    }
    {
        miter::Tree x = t;
        x.nodes.pop_back();
        EXPECT_FALSE(miter::to_oblivious(x, o));
    }
    // A leaf-wise model is never compacted, even when a tree has the symmetric layout.
    miter::Model lw = full;
    lw.params.grow_policy = miter::GrowPolicy::Leafwise;
    EXPECT_EQ(miter::compact_model_trees(lw), 0U);
    // A mix of forms predicts as the full model.
    miter::Model mixed = full;
    ASSERT_TRUE(miter::to_oblivious(full.trees[1], mixed.trees[1]));
    expect_bits(evaluate(mixed, d, 0), evaluate(full, d, 0), "mixed forms");
    // A file with both forms (format 3) loads in one form: oblivious, or full with the opt-out.
    const std::string mixed_json = miter::model_to_json(mixed);
    EXPECT_NE(mixed_json.find("\"format_version\": 3"), std::string::npos);
    for (const bool on : {true, false}) {
        const CompactSwitch sw(on);
        const miter::Model mixed_loaded = miter::model_from_json(mixed_json);
        for (const miter::Tree& lt : mixed_loaded.trees) {
            EXPECT_EQ(lt.oblivious, on);
        }
        expect_bits(evaluate(mixed_loaded, d, 0), evaluate(full, d, 0), "mixed forms loaded");
    }
}

TEST(ObliviousTest, DepthZeroTrees) {
    // A tree with no split (one leaf): single-output and vector, through JSON and lignum.
    for (const bool vec : {false, true}) {
        miter::Model m;
        m.objective = vec ? miter::Objective::Multiclass : miter::Objective::Regression;
        m.n_classes = vec ? 3U : 1U;
        if (vec) {
            m.init_scores = {0.1, 0.2, 0.3};
        }
        m.n_features = 1U;
        m.best_iteration = 2U;
        m.feature_names = {"x"};
        m.feature_kinds = {0U};
        m.quantizers = {{0.0, 1.0, false, {}}};
        m.cat_features.resize(1U);
        m.params.grow_policy = miter::GrowPolicy::Symmetric;
        m.params.multiclass_trees = miter::MulticlassTrees::Shared;
        for (int r = 0; r < 2; ++r) {
            miter::Tree t;
            t.oblivious = true;
            t.n_leaves = 1U;
            t.leaf_values =
                vec ? std::vector<double>{0.5, -0.25, 0.125} : std::vector<double>{0.75};
            m.trees.push_back(t);
        }
        const miter::Model ex = miter::expand_model_trees(m);
        ASSERT_EQ(ex.trees[0].nodes.size(), 1U);
        std::vector<double> x = {0.0, 1.0, std::nan("")};
        std::vector<miter::NumericColumnView> views(1U);
        views[0].f64 = x.data();
        views[0].row_stride = 1U;
        const std::size_t w = vec ? 3U : 1U;
        std::vector<double> r1(3U * w);
        std::vector<double> r2(3U * w);
        miter::Evaluator::predict_raw_views(m, 3U, views, r1.data());
        miter::Evaluator::predict_raw_views(ex, 3U, views, r2.data());
        expect_bits(r1, r2, "depth 0");
        for (const bool on : {true, false}) {
            const CompactSwitch sw(on);
            const miter::Model loaded = miter::model_from_json(miter::model_to_json(m));
            EXPECT_EQ(miter::model_to_json(loaded), miter::model_to_json(on ? m : ex));
            EXPECT_EQ(loaded.shared_rounds(), vec);
        }
        for (const bool keep : {false, true}) {
            const lignum::Model lm = miter::to_lignum(m, 0, true, 0, keep);
            EXPECT_FALSE(lm.symmetric_only); // no tree 2 deep: lignum builds complete trees
            std::vector<double> r3(3U * w);
            miter::lignum_predict_raw(lm, m, 3U, views, {}, r3.data(), 1);
            expect_bits(r3, r2, "depth 0 lignum");
        }
    }
}

TEST(ObliviousTest, NanVersusRestLevelsGoToLignumAsTheirFullForm) {
    // A NaN-vs-rest split (threshold 65535) goes to lignum with its children swapped; as a level
    // of an oblivious tree that flips the level's bit of every leaf index instead.
    const Data d = make_data(9);
    for (const bool vec : {false, true}) {
        Config c;
        c.depth = 4;
        if (vec) {
            c.obj = miter::Objective::Multiclass;
            c.K = 4U;
            c.mc = miter::MulticlassTrees::Shared;
        }
        miter::Model m = fit(d, c, true).model;
        ASSERT_GE(m.trees.size(), 3U);
        const auto nan_vs_rest = [&](miter::Tree& t, std::size_t level) {
            miter::Node& n = t.nodes.at(level);
            n.kind = miter::NodeKind::Axis;
            n.feature = 1U; // the column with NaNs
            n.threshold_u16 = 65535U;
            n.nan_go_left = (level % 2U) == 0U;
        };
        nan_vs_rest(m.trees[0], 1U);
        nan_vs_rest(m.trees[1], 0U);
        nan_vs_rest(m.trees[1], 3U);
        nan_vs_rest(m.trees[2], 0U);
        nan_vs_rest(m.trees[2], 1U);
        nan_vs_rest(m.trees[2], 2U);
        nan_vs_rest(m.trees[2], 3U);
        const miter::Model full = miter::expand_model_trees(m);
        const std::vector<double> raw = evaluate(full, d, 0);
        expect_bits(evaluate(m, d, 0), raw, "evaluator");
        for (const bool binned : {true, false}) {
            expect_bits(via_lignum(m, d, 0, binned, 0, true), raw, "oblivious trees");
            expect_bits(via_lignum(m, d, 0, binned, 0, false), raw, "full trees");
        }
    }
}

TEST(ObliviousTest, JsonRejectsMalformedObliviousTrees) {
    const Data d = make_data(8);
    Config c;
    c.depth = 3;
    c.rounds = 3;
    const miter::Model m = fit(d, c, true).model;
    const std::string json = miter::model_to_json(m);
    ASSERT_NE(json.find("\"depth\": 3"), std::string::npos);
    auto replace_first = [](std::string s, const std::string& from, const std::string& to) {
        const auto pos = s.find(from);
        EXPECT_NE(pos, std::string::npos) << from;
        return s.replace(pos, from.size(), to);
    };
    const CompactSwitch off(false);
    EXPECT_NO_THROW(miter::model_from_json(json));
    const auto bad = [&](const std::string& from, const std::string& to) {
        EXPECT_THROW(miter::model_from_json(replace_first(json, from, to)), std::runtime_error)
            << from << " -> " << to;
    };
    // format below 3
    bad("\"format_version\": 3", "\"format_version\": 2");
    bad("\"format_version\": 3", "\"format_version\": 1");
    bad("\"format_version\": 3", "\"format_version\": 5");
    // depth out of bounds or not matching the levels
    bad("\"depth\": 3", "\"depth\": -1");
    bad("\"depth\": 3", "\"depth\": 9");
    bad("\"depth\": 3", "\"depth\": 64");
    bad("\"depth\": 3", "\"depth\": 2");
    bad("\"depth\": 3", "\"depth\": 4");
    bad("\"depth\": 3", "\"depth\": 3.5");
    // leaf table one value short / long, not finite, not numbers, missing
    bad("\"leaf_values\": [", "\"leaf_values\": [0.5, ");
    bad("\"leaf_values\": [", "\"leaf_values\": [1e999, ");
    bad("\"leaf_values\": [", "\"leaf_values\": [\"x\", ");
    bad("\"leaf_values\": [", "\"x_leaf_values\": [");
    {
        const std::string needle = "\"leaf_values\": [";
        const auto pos = json.find(needle);
        const auto comma = json.find(',', pos + needle.size());
        std::string short_lv = json;
        short_lv.erase(pos + needle.size(), comma - (pos + needle.size()) + 1U);
        EXPECT_THROW(miter::model_from_json(short_lv), std::runtime_error);
    }
    // a level that is a leaf, an unknown kind, a feature out of range, a level that is not an
    // object, levels not an array
    bad("\"levels\": [\n      {\"kind\": \"",
        "\"levels\": [\n      {\"leaf_value\": 0.5, \"kind\": \"leaf\", \"x\": \"");
    bad("\"levels\": [\n      {\"kind\": \"", "\"levels\": [\n      {\"kind\": \"bogus");
    bad("\"levels\": [\n      {", "\"levels\": [\n      7, {");
    bad("\"levels\": [", "\"levels\": 3, \"x\": [");
    {
        // every axis feature index out of range
        std::string s = json;
        for (std::size_t pos = s.find("\"feature\": "); pos != std::string::npos;
             pos = s.find("\"feature\": ", pos + 1U)) {
            s.replace(pos, 11U, "\"feature\": 9");
        }
        EXPECT_THROW(miter::model_from_json(s), std::runtime_error);
    }
    // a tree with both forms (audit finding 3), child links in a level
    bad("\"depth\": 3,", "\"depth\": 3, \"n_leaves\": 8,");
    bad("\"depth\": 3,", "\"depth\": 3, \"nodes\": [],");
    bad("\"levels\": [\n      {", "\"levels\": [\n      {\"left_child\": 1, \"right_child\": 2, ");
    bad("\"levels\": [\n      {", "\"levels\": [\n      {\"left_child\": 999999, ");
    bad("\"levels\": [\n      {", "\"levels\": [\n      {\"right_child\": 0, ");
    // a vector-sized table in a model that is not multiclass
    {
        miter::Model v = m;
        v.trees[0].leaf_values.resize(v.trees[0].leaf_values.size() * 3U, 0.0);
        EXPECT_THROW(miter::model_from_json(miter::model_to_json(v)), std::runtime_error);
    }
}

TEST(ObliviousTest, LegacyFormatsOnRequest) {
    const Data d = make_data(9);
    Config c;
    c.depth = 4;
    c.rounds = 4;
    const miter::Model m = fit(d, c, true).model;
    const std::string full = miter::model_to_json(fit(d, c, false).model);
    ASSERT_NE(full.find("\"format_version\": 1"), std::string::npos);
    EXPECT_EQ(miter::model_to_json(m, 1), full);
    std::string as2 = full;
    as2.replace(as2.find("\"format_version\": 1"), 19U, "\"format_version\": 2");
    EXPECT_EQ(miter::model_to_json(m, 2), as2);
    EXPECT_EQ(miter::model_to_json(m, 0), miter::model_to_json(m));
    for (const int bad : {-1, 5, 99}) {
        EXPECT_THROW((void)miter::model_to_json(m, bad), std::invalid_argument) << bad;
    }
    // Shared multiclass rounds need format 2.
    Config mc;
    mc.obj = miter::Objective::Multiclass;
    mc.K = 5U;
    mc.mc = miter::MulticlassTrees::Shared;
    mc.depth = 3;
    mc.rounds = 3;
    const miter::Model shared = fit(d, mc, true).model;
    ASSERT_TRUE(shared.shared_rounds());
    EXPECT_THROW((void)miter::model_to_json(shared, 1), std::invalid_argument);
    EXPECT_EQ(miter::model_to_json(shared, 2), miter::model_to_json(fit(d, mc, false).model));
}
