// Audit of the oblivious tree form (MITER_EXP_COMPACT_TREES): hand-made format 3 files that must
// be refused or load and predict like their expansion, oblique splits with k up to 8 and many
// missing inputs, and a switch flipped while a fit runs. Meant for the sanitizer build too.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <gtest/gtest.h>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/booster.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "model/lignum_bridge.hpp"
#include "model/lignum_export.hpp"
#include "model/oblivious.hpp"

namespace {

constexpr std::size_t kN = 800U;
constexpr std::size_t kNum = 5U;

struct CompactSwitch {
    explicit CompactSwitch(int v) { miter::set_compact_trees_override(v); }
    CompactSwitch(const CompactSwitch&) = delete;
    CompactSwitch& operator=(const CompactSwitch&) = delete;
    ~CompactSwitch() { miter::set_compact_trees_override(-1); }
};

struct Data {
    std::vector<double> num;
    std::vector<std::int32_t> c0;
    std::vector<std::int32_t> c1;
    std::vector<double> z;
    std::vector<miter::NumericColumnView> num_views;
    std::vector<miter::CategoricalColumnView> cat_views;
};

/// 5 numeric columns (a quarter of x0 and x3 missing, some infinities), a 5-category and a
/// 50-category column (missing and unseen codes at predict time when `predict` is set).
Data make_data(std::uint64_t seed, bool predict) {
    Data d;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    d.num.resize(kNum * kN);
    d.c0.resize(kN);
    d.c1.resize(kN);
    d.z.resize(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        for (std::size_t j = 0; j < kNum; ++j) {
            d.num[j * kN + i] = norm(rng);
        }
        d.c0[i] = static_cast<std::int32_t>(rng() % 5U);
        d.c1[i] = static_cast<std::int32_t>(rng() % 50U);
        d.z[i] = d.num[i] + d.num[kN + i] * d.num[2U * kN + i] + 0.5 * (d.c0[i] % 3) +
                 0.2 * (d.c1[i] % 7) + 0.3 * norm(rng);
        if (rng() % 4U == 0U) {
            d.num[i] = std::nan("");
        }
        if (rng() % 4U == 0U) {
            d.num[3U * kN + i] = std::nan("");
        }
        if (predict) {
            if (i % 11U == 0U) {
                d.c0[i] = -1;
            }
            if (i % 13U == 0U) {
                d.c1[i] = 50; // a category training never saw
            }
            if (i % 17U == 0U) {
                d.num[4U * kN + i] = (i % 2U == 0U) ? INFINITY : -INFINITY;
            }
            if (i % 29U == 0U) {
                for (std::size_t j = 0; j < kNum; ++j) {
                    d.num[j * kN + i] = std::nan("");
                }
            }
        }
    }
    d.num_views.resize(kNum);
    for (std::size_t j = 0; j < kNum; ++j) {
        d.num_views[j].f64 = d.num.data() + j * kN;
    }
    d.cat_views.resize(2U);
    for (int c = 0; c < 5; ++c) {
        d.cat_views[0].vocab.push_back(std::to_string(c));
    }
    for (int c = 0; c < 51; ++c) {
        d.cat_views[1].vocab.push_back(std::to_string(c));
    }
    d.cat_views[0].indices = d.c0.data();
    d.cat_views[1].indices = d.c1.data();
    return d;
}

std::vector<double> evaluate(const miter::Model& m, const Data& d, std::size_t it, int jobs = 1) {
    std::vector<double> raw(kN * m.n_outputs());
    miter::Evaluator::predict_raw_mixed(m, kN, d.num_views, d.cat_views, raw.data(), it, jobs);
    return raw;
}

bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<std::uint64_t>(a[i]) != std::bit_cast<std::uint64_t>(b[i])) {
            return false;
        }
    }
    return true;
}

miter::TrainResult fit(const Data& d, miter::Objective obj, std::size_t K, miter::Params prm) {
    std::vector<miter::FeatureKind> kinds(kNum, miter::FeatureKind::Numeric);
    kinds.push_back(miter::FeatureKind::Categorical);
    kinds.push_back(miter::FeatureKind::Categorical);
    const std::vector<std::string> names = {"x0", "x1", "x2", "x3", "x4", "c", "h"};
    const auto ds = miter::Dataset::fit_mixed(kN, kinds, names, d.num_views, d.cat_views);
    std::vector<double> y(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        if (obj == miter::Objective::Regression) {
            y[i] = d.z[i];
        } else {
            const double t = std::tanh(d.z[i] / 2.0) * 0.5 + 0.5;
            y[i] = std::min(static_cast<double>(K - 1U), std::floor(t * static_cast<double>(K)));
        }
    }
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.early_stopping_rounds = 0;
    return miter::fit_booster(ds, obj, y, {}, nullptr, {}, {}, prm);
}

} // namespace

// Every file of $MITER_AUDIT_JSON_DIR (written by the audit's generator) is refused with an
// exception or loads, predicts (evaluator, lignum when it takes the model) and expands to a model
// that predicts the same bits. Under the sanitizers this also shows that no file reads out of
// bounds.
TEST(ObliviousAuditTest, AdversarialFilesRefusedOrConsistent) {
    const char* dir = std::getenv("MITER_AUDIT_JSON_DIR");
    if (dir == nullptr) {
        GTEST_SKIP() << "MITER_AUDIT_JSON_DIR not set";
    }
    const Data d = make_data(11, true);
    std::size_t loaded = 0;
    std::size_t refused = 0;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        for (const int flag : {0, 1}) {
            const CompactSwitch sw(flag);
            miter::Model m;
            try {
                m = miter::load_model_json(e.path().string());
            } catch (const std::exception&) {
                refused += (flag == 0) ? 1U : 0U;
                continue;
            }
            loaded += (flag == 0) ? 1U : 0U;
            const miter::Model full = miter::expand_model_trees(m);
            for (const std::size_t it : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
                EXPECT_TRUE(same_bits(evaluate(m, d, it), evaluate(full, d, it)))
                    << e.path() << " it=" << it;
            }
            EXPECT_TRUE(same_bits(evaluate(m, d, 0, 4), evaluate(m, d, 0, 1))) << e.path();
            try {
                const lignum::Model lm = miter::to_lignum(m, 0, true, 0);
                std::vector<double> raw(kN * m.n_outputs());
                miter::lignum_predict_raw(lm, m, kN, d.num_views, d.cat_views, raw.data(), 1);
                const lignum::Model lf = miter::to_lignum(full, 0, true, 0);
                std::vector<double> rf(kN * m.n_outputs());
                miter::lignum_predict_raw(lf, full, kN, d.num_views, d.cat_views, rf.data(), 1);
                EXPECT_TRUE(same_bits(raw, rf)) << e.path();
            } catch (const std::invalid_argument&) {
                // k > 3 oblique splits are not exported in either form.
                EXPECT_THROW((void)miter::export_raw_forest(full), std::invalid_argument);
            }
            const std::string j = miter::model_to_json(m);
            EXPECT_EQ(miter::model_to_json(miter::model_from_json(j)), j) << e.path();
            (void)m.feature_importances_split();
            (void)m.feature_importances_gain();
        }
    }
    EXPECT_GT(loaded, 0U);
    EXPECT_GT(refused, 0U);
}

// Oblique splits with k = 4..8 (int64 weights) and many missing inputs: compact == full.
TEST(ObliviousAuditTest, WideObliqueAndMissingInputs) {
    const Data d = make_data(21, false);
    const Data p = make_data(22, true);
    for (const int k : {4, 6, 8}) {
        for (const int K : {1, 2, 4}) {
            SCOPED_TRACE("k=" + std::to_string(k) + " K=" + std::to_string(K));
            miter::Params prm{};
            prm.max_depth = 8;
            prm.min_data_in_leaf = 1;
            prm.m_mult = 8;
            prm.k_proj = k;
            prm.learning_rate = 0.3;
            prm.n_estimators = 10;
            prm.random_state = static_cast<std::uint64_t>(k);
            prm.multiclass_trees =
                (K == 4) ? miter::MulticlassTrees::Shared : miter::MulticlassTrees::Auto;
            const miter::Objective obj = (K == 1)   ? miter::Objective::Regression
                                         : (K == 2) ? miter::Objective::Binary
                                                    : miter::Objective::Multiclass;
            miter::TrainResult a;
            miter::TrainResult b;
            {
                const CompactSwitch off(0);
                a = fit(d, obj, static_cast<std::size_t>(K), prm);
            }
            {
                const CompactSwitch on(1);
                b = fit(d, obj, static_cast<std::size_t>(K), prm);
            }
            bool wide = false;
            for (const auto& t : b.model.trees) {
                ASSERT_TRUE(t.oblivious);
                for (const auto& n : t.nodes) {
                    wide = wide || (n.kind == miter::NodeKind::Oblique && n.oblique_k > 3U);
                }
            }
            EXPECT_TRUE(wide);
            EXPECT_EQ(miter::model_to_json(miter::expand_model_trees(b.model)),
                      miter::model_to_json(a.model));
            for (const std::size_t it : {std::size_t{0}, std::size_t{1}, std::size_t{5}}) {
                EXPECT_TRUE(same_bits(evaluate(b.model, p, it), evaluate(a.model, p, it)));
            }
            EXPECT_TRUE(same_bits(evaluate(b.model, p, 0, 4), evaluate(a.model, p, 0, 1)));
        }
    }
}

// The switch is read once when a fit starts: flipping it while the fit runs leaves every tree of
// the model in one form.
TEST(ObliviousAuditTest, SwitchFlippedDuringFit) {
    const Data d = make_data(31, false);
    miter::Params prm{};
    prm.max_depth = 6;
    prm.learning_rate = 0.1;
    prm.n_estimators = 60;
    prm.n_jobs = 2;
    prm.multiclass_trees = miter::MulticlassTrees::Shared;
    std::atomic<bool> stop{false};
    std::thread flipper([&] {
        int v = 0;
        while (!stop.load()) {
            miter::set_compact_trees_override(v);
            v ^= 1;
            std::this_thread::yield();
        }
    });
    std::vector<miter::TrainResult> fits;
    for (int r = 0; r < 4; ++r) {
        fits.push_back(fit(d, miter::Objective::Multiclass, 4U, prm));
    }
    stop.store(true);
    flipper.join();
    miter::set_compact_trees_override(-1);
    std::string ref;
    for (const auto& f : fits) {
        std::size_t obl = 0;
        for (const auto& t : f.model.trees) {
            obl += t.oblivious ? 1U : 0U;
        }
        EXPECT_TRUE(obl == 0U || obl == f.model.trees.size());
        const std::string j = miter::model_to_json(miter::expand_model_trees(f.model));
        if (ref.empty()) {
            ref = j;
        }
        EXPECT_EQ(j, ref);
    }
}
