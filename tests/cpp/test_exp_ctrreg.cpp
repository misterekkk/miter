// MITER_EXP_CTRREG=borders (research switch, off by default; core/exp_ctrreg.hpp): regression
// CTRs on the target binarized at CatBoost's MinEntropy border. The border, the ordered (leak-free)
// CTR on the binary target, the model's tables against a brute-force reference, thread-count
// determinism, the off switch and lignum's bitwise equality with miter's evaluator.
#include <miter/miter.hpp>

#include <lignum/lignum.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/booster.hpp"
#include "core/ctr.hpp"
#include "core/exp_ctrreg.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"
#include "model/lignum_bridge.hpp"

namespace {

class ScopedCtrReg {
public:
    explicit ScopedCtrReg(const char* v) {
        const char* old = std::getenv("MITER_EXP_CTRREG"); // NOLINT(concurrency-mt-unsafe)
        had_ = old != nullptr;
        if (had_) {
            old_ = old;
        }
        put(v);
    }
    ~ScopedCtrReg() { put(had_ ? old_.c_str() : nullptr); }
    ScopedCtrReg(const ScopedCtrReg&) = delete;
    ScopedCtrReg& operator=(const ScopedCtrReg&) = delete;
    ScopedCtrReg(ScopedCtrReg&&) = delete;
    ScopedCtrReg& operator=(ScopedCtrReg&&) = delete;

private:
    static void put(const char* v) {
#ifdef _WIN32
        _putenv_s("MITER_EXP_CTRREG", v == nullptr ? "" : v);
#else
        if (v == nullptr) {
            unsetenv("MITER_EXP_CTRREG"); // NOLINT(concurrency-mt-unsafe)
        } else {
            setenv("MITER_EXP_CTRREG", v, 1); // NOLINT(concurrency-mt-unsafe)
        }
#endif
    }
    bool had_ = false;
    std::string old_;
};

TEST(ExpCtrRegTest, MinEntropyBorderAndSwitch) {
    double b = 0.0;
    // Distinct values 1, 2, 3, 100 with counts 1, 2, 1, 1: the cuts give 1|4, 3|2, 4|1; 3|2 is the
    // most balanced (min L ln L + R ln R), so the border is (2 + 3) / 2.
    const std::vector<double> y1 = {1.0, 2.0, 2.0, 3.0, 100.0};
    ASSERT_TRUE(miter::exp_ctrreg::min_entropy_border(y1, b));
    EXPECT_EQ(b, 2.5);
    // An extreme value does not move the border.
    const std::vector<double> y2 = {1.0, 2.0, 2.0, 3.0, 1e12};
    ASSERT_TRUE(miter::exp_ctrreg::min_entropy_border(y2, b));
    EXPECT_EQ(b, 2.5);
    // Ties stay on one side: 0 x4, 1, 2 -> 4|2 beats 5|1.
    const std::vector<double> y3 = {0.0, 1.0, 0.0, 2.0, 0.0, 0.0};
    ASSERT_TRUE(miter::exp_ctrreg::min_entropy_border(y3, b));
    EXPECT_EQ(b, 0.5);
    // Symmetric tie (2|2 either way impossible; 1|3 vs 3|1 tie): the first cut wins.
    const std::vector<double> y4 = {5.0, 6.0, 6.0, 6.0, 7.0};
    ASSERT_TRUE(miter::exp_ctrreg::min_entropy_border(y4, b));
    EXPECT_EQ(b, 5.5);
    const std::vector<double> yc = {3.0, 3.0, 3.0};
    EXPECT_FALSE(miter::exp_ctrreg::min_entropy_border(yc, b));
    // Even n, no ties: the median cut.
    std::vector<double> ye;
    for (int i = 0; i < 10; ++i) {
        ye.push_back(static_cast<double>(i * i));
    }
    ASSERT_TRUE(miter::exp_ctrreg::min_entropy_border(ye, b));
    EXPECT_EQ(b, 0.5 * 16.0 + 0.5 * 25.0);

    {
        const ScopedCtrReg e("borders");
        EXPECT_TRUE(miter::exp_ctrreg::borders_from_env());
    }
    {
        const ScopedCtrReg e("off");
        EXPECT_FALSE(miter::exp_ctrreg::borders_from_env());
    }
    {
        const ScopedCtrReg e(nullptr);
        EXPECT_FALSE(miter::exp_ctrreg::borders_from_env());
    }
    {
        const ScopedCtrReg e("mean");
        EXPECT_THROW((void)miter::exp_ctrreg::borders_from_env(), std::invalid_argument);
    }
}

TEST(ExpCtrRegTest, OrderedBinaryCtrIsLeakFreeAndOutlierProof) {
    const std::vector<std::string> vocab = {"a", "b", "c"};
    const std::vector<std::int32_t> codes = {0, 1, 0, 2, 0, 1, 1, 0, 2, 0, 1, 0};
    std::vector<double> y = {1.0, 4.0, 2.0, -3.0, 8.0, 0.0, 9.0, 5.0, 0.5, 6.0, 3.0, 7.0};
    const std::size_t n = codes.size();
    const auto ds = miter::Dataset::fit_mixed(n, {miter::FeatureKind::Categorical}, {"c0"}, {},
                                              {miter::CategoricalColumnView{vocab, codes.data()}});
    miter::Params prm{};
    prm.grow_policy = miter::GrowPolicy::Symmetric;
    prm.max_ctr_complexity = 1;
    prm.ctr_n_permutations = 2;
    prm.random_state = 5U;
    prm.max_cat_to_onehot = 0; // 3 categories: CTR candidates all the same
    prm.ctr_min_cardinality = 0;
    miter::CtrTrainingState state;
    state.prepare(ds, prm);
    ASSERT_EQ(state.perms.size(), 2U);
    std::vector<std::uint64_t> hashes(n);
    const std::uint32_t f0 = 0U;
    miter::compute_projection_hashes(ds, std::span<const std::uint32_t>(&f0, 1U), hashes.data());

    constexpr std::array<double, 3> priors = {0.0, 0.5, 1.0};
    auto run = [&](const std::vector<double>& yy, std::vector<float>& out) {
        double border = 0.0;
        EXPECT_TRUE(miter::exp_ctrreg::min_entropy_border(yy, border));
        std::vector<double> yb;
        miter::exp_ctrreg::binarize(yy, border, yb);
        out.assign(3U * n, 0.0f);
        (void)miter::compute_online_ctr_multi_prior(hashes.data(), n, state.perms[0], yb.data(),
                                                    nullptr, priors, 1.0, state.scratch,
                                                    out.data());
        return yb;
    };
    std::vector<float> got;
    const std::vector<double> yb = run(y, got);
    // Brute force along the permutation: the share above the border among the earlier rows of the
    // same category, shrunk to each prior with weight 1.
    std::map<std::uint64_t, std::pair<double, double>> seen;
    for (const std::uint32_t i : state.perms[0]) {
        const auto [cnt, above] = seen[hashes[i]];
        for (std::size_t p = 0; p < 3U; ++p) {
            EXPECT_EQ(got[p * n + i], static_cast<float>((above + priors[p]) / (cnt + 1.0)));
        }
        seen[hashes[i]] = {cnt + 1.0, above + yb[i]};
    }
    // Leak-free: a row's CTR does not read its own target. Flip the binary target of the last row
    // of the permutation (it is nobody's history): no CTR changes, its own included.
    const std::uint32_t last = state.perms[0].back();
    std::vector<double> yb_flip = yb;
    yb_flip[last] = 1.0 - yb_flip[last];
    std::vector<float> got_flip(3U * n);
    (void)miter::compute_online_ctr_multi_prior(hashes.data(), n, state.perms[0], yb_flip.data(),
                                                nullptr, priors, 1.0, state.scratch,
                                                got_flip.data());
    for (std::size_t k = 0; k < 3U * n; ++k) {
        EXPECT_EQ(got_flip[k], got[k]);
    }
    // Outlier-proof: making an above-border target extreme changes nothing at all.
    std::vector<double> y_out = y;
    for (std::size_t i = 0; i < n; ++i) {
        if (yb[i] > 0.5) {
            y_out[i] = 1e15;
            break;
        }
    }
    std::vector<float> got_out;
    (void)run(y_out, got_out);
    for (std::size_t k = 0; k < 3U * n; ++k) {
        EXPECT_EQ(got_out[k], got[k]);
    }
}

struct RegData {
    std::vector<std::string> vocab;
    std::vector<std::int32_t> codes;
    std::vector<double> x;
    std::vector<double> y;
};

RegData make_reg(std::size_t n, std::uint64_t seed) {
    RegData d;
    for (int k = 0; k < 20; ++k) {
        d.vocab.push_back("lv" + std::to_string(k));
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    d.codes.resize(n);
    d.x.resize(n);
    d.y.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        d.codes[i] = (i % 37U == 0U) ? -1 : static_cast<std::int32_t>(rng() % 20U);
        d.x[i] = norm(rng);
        const double eff = (d.codes[i] >= 0) ? 0.3 * static_cast<double>(d.codes[i] % 7) : 0.0;
        d.y[i] = eff + 0.5 * d.x[i] + 0.3 * norm(rng) + ((i % 97U == 5U) ? 80.0 : 0.0);
    }
    return d;
}

miter::Params reg_params(int n_jobs) {
    miter::Params p{};
    p.n_estimators = 25;
    p.learning_rate = 0.2;
    p.grow_policy = miter::GrowPolicy::Symmetric;
    p.max_depth = 4;
    p.max_ctr_complexity = 1;
    p.ctr_n_permutations = 3;
    p.early_stopping_rounds = 0;
    p.random_state = 17U;
    p.bagging_fraction = 0.8;
    p.n_jobs = n_jobs;
    return p;
}

TEST(ExpCtrRegTest, ModelTablesMatchReferenceAndThreadsAgree) {
    constexpr std::size_t n = 700U;
    const RegData d = make_reg(n, 99U);
    const auto ds =
        miter::Dataset::fit_mixed(n, {miter::FeatureKind::Numeric, miter::FeatureKind::Categorical},
                                  {"x", "c"}, {miter::NumericColumnView{d.x.data(), nullptr, 1U}},
                                  {miter::CategoricalColumnView{d.vocab, d.codes.data()}});

    miter::TrainResult off;
    {
        const ScopedCtrReg e(nullptr);
        off = miter::fit_booster(ds, miter::Objective::Regression, d.y, {}, nullptr, {}, {},
                                 reg_params(1));
    }
    {
        const ScopedCtrReg e("off");
        const auto off2 = miter::fit_booster(ds, miter::Objective::Regression, d.y, {}, nullptr, {},
                                             {}, reg_params(1));
        EXPECT_EQ(miter::model_to_json(off.model), miter::model_to_json(off2.model));
    }
    const ScopedCtrReg e("borders");
    const auto r1 = miter::fit_booster(ds, miter::Objective::Regression, d.y, {}, nullptr, {}, {},
                                       reg_params(1));
    const auto r4 = miter::fit_booster(ds, miter::Objective::Regression, d.y, {}, nullptr, {}, {},
                                       reg_params(4));
    auto m4 = r4.model;
    m4.params.n_jobs = 1;
    const std::string j1 = miter::model_to_json(r1.model);
    EXPECT_EQ(j1, miter::model_to_json(m4));
    const auto r1b = miter::fit_booster(ds, miter::Objective::Regression, d.y, {}, nullptr, {}, {},
                                        reg_params(1));
    EXPECT_EQ(j1, miter::model_to_json(r1b.model));
    EXPECT_NE(j1, miter::model_to_json(off.model));

    // The off model's TargetMean tables hold means of y (some > 1 with the outliers); the borders
    // model's hold shares: (rows above + prior) / (rows + 1), prior in {0, 0.5, 1}.
    double border = 0.0;
    ASSERT_TRUE(miter::exp_ctrreg::min_entropy_border(d.y, border));
    std::vector<std::uint64_t> hashes(n);
    const std::uint32_t fc = 1U;
    miter::compute_projection_hashes(ds, std::span<const std::uint32_t>(&fc, 1U), hashes.data());
    std::map<std::uint64_t, std::pair<double, double>> agg; // key -> (rows, rows above)
    for (std::size_t i = 0; i < n; ++i) {
        auto& a = agg[hashes[i]];
        a.first += 1.0;
        a.second += (d.y[i] > border) ? 1.0 : 0.0;
    }
    std::size_t n_tm = 0U;
    for (const auto& tb : r1.model.ctr_tables) {
        if (tb.kind != miter::CtrKind::TargetMean) {
            continue;
        }
        ++n_tm;
        ASSERT_EQ(r1.model.ctr_projections[tb.projection].cat_features,
                  (std::vector<std::uint32_t>{1U}));
        const double prior = static_cast<double>(tb.default_value);
        EXPECT_TRUE(prior == 0.0 || prior == 0.5 || prior == 1.0);
        EXPECT_EQ(tb.values.size(), agg.size());
        for (const auto& [key, a] : agg) {
            EXPECT_EQ(miter::lookup_ctr_table(tb, key),
                      static_cast<float>((a.second + prior) / (a.first + 1.0)));
        }
    }
    EXPECT_GE(n_tm, 1U);
    bool off_has_big = false;
    for (const auto& tb : off.model.ctr_tables) {
        for (const float v : tb.values) {
            off_has_big = off_has_big || (tb.kind == miter::CtrKind::TargetMean && v > 1.0f);
        }
    }
    EXPECT_TRUE(off_has_big);

    // Prediction: lignum equals miter's evaluator bit for bit, unseen and missing included; the
    // JSON round trip predicts the same.
    constexpr std::size_t m = 200U;
    std::vector<std::string> tv = d.vocab;
    tv.emplace_back("unseen");
    std::vector<std::int32_t> tc(d.codes.begin(), d.codes.begin() + m);
    for (std::size_t i = 0; i < 20U; ++i) {
        tc[i] = static_cast<std::int32_t>(d.vocab.size());
        tc[i + 20U] = -1;
    }
    const std::vector<miter::NumericColumnView> tn = {{d.x.data(), nullptr, 1U}};
    const std::vector<miter::CategoricalColumnView> tcat = {{tv, tc.data()}};
    std::vector<double> ref(m);
    miter::Evaluator::predict_raw_mixed(r1.model, m, tn, tcat, ref.data(), 0, 1);
    const miter::Model loaded = miter::model_from_json(j1);
    std::vector<double> rl(m);
    miter::Evaluator::predict_raw_mixed(loaded, m, tn, tcat, rl.data(), 0, 1);
    for (const bool binned : {false, true}) {
        const lignum::Model lm = miter::to_lignum(r1.model, 0, binned);
        EXPECT_EQ(lm.n_ctr_tables, r1.model.ctr_tables.size());
        std::vector<double> got(m);
        miter::lignum_predict_raw(lm, r1.model, m, tn, tcat, got.data(), 1);
        for (std::size_t i = 0; i < m; ++i) {
            ASSERT_EQ(std::bit_cast<std::uint64_t>(got[i]), std::bit_cast<std::uint64_t>(ref[i]));
        }
    }
    for (std::size_t i = 0; i < m; ++i) {
        ASSERT_EQ(std::bit_cast<std::uint64_t>(rl[i]), std::bit_cast<std::uint64_t>(ref[i]));
    }
}

} // namespace
