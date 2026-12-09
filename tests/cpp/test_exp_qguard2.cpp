// MITER_EXP_QGUARD2 ("two views", notes/fixmodel/QGUARD_98_DIAG.md section 4): axis bins and axis
// splits use quantile (rank-scale) codes, oblique projections keep the linear codes.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/booster.hpp"
#include "data/dataset.hpp"
#include "model/evaluator.hpp"
#include "model/json_io.hpp"

namespace {

class ScopedEnv {
public:
    ScopedEnv(std::string key, const std::string& value) : key_(std::move(key)) {
        const char* old = std::getenv(key_.c_str()); // NOLINT(concurrency-mt-unsafe)
        old_ = (old == nullptr) ? std::string() : std::string(old);
        put(key_, value);
    }
    ~ScopedEnv() { put(key_, old_); }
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
    std::string key_;
    std::string old_;
};

constexpr std::size_t kCols = 4;

// Row-major: col 0 lognormal(0, 3) with 10% NaN (skewed: linear codes crush its bulk), col 1
// normal, col 2 lognormal(0, 2), col 3 constant.
std::vector<double> make_x(std::size_t n, unsigned seed) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::vector<double> x(n * kCols);
    for (std::size_t i = 0; i < n; ++i) {
        const double a = std::exp(3.0 * nd(gen));
        x[i * kCols + 0] = (ud(gen) < 0.1) ? std::numeric_limits<double>::quiet_NaN() : a;
        x[i * kCols + 1] = nd(gen);
        x[i * kCols + 2] = std::exp(2.0 * nd(gen));
        x[i * kCols + 3] = 7.0;
    }
    return x;
}

std::vector<double> make_y(const std::vector<double>& x, std::size_t n) {
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double a = x[i * kCols + 0];
        y[i] =
            (std::isnan(a) ? 0.0 : 0.001 * a) + std::log(x[i * kCols + 2]) + 0.5 * x[i * kCols + 1];
    }
    return y;
}

miter::Dataset fit_ds(const std::vector<double>& x, std::size_t n,
                      miter::QuantizerMode mode = miter::QuantizerMode::Linear) {
    miter::DataConfig cfg;
    cfg.quantizer_mode = mode;
    return miter::Dataset::fit_numeric(x.data(), n, kCols, false, cfg);
}

miter::Params sym_params(int n_jobs) {
    miter::Params p;
    p.grow_policy = miter::GrowPolicy::Symmetric;
    p.max_depth = 4;
    p.n_estimators = 40;
    p.learning_rate = 0.2;
    p.early_stopping_rounds = 0;
    p.n_jobs = n_jobs;
    return p;
}

} // namespace

// Off: one view, nothing extra. On: the linear codes are untouched, the axis view (codes, bins)
// is the quantile quantizer's, and columns already non-linear (constant) keep a single view.
TEST(ExpQguard2, DatasetTwoViews) {
    const std::size_t n = 2000;
    const auto x = make_x(n, 1U);
    const miter::Dataset off = fit_ds(x, n);
    EXPECT_FALSE(off.two_view());
    EXPECT_EQ(off.axis_codes_data(), off.codes_col_major().data());

    const miter::Dataset quant = fit_ds(x, n, miter::QuantizerMode::Quantile);
    const ScopedEnv env("MITER_EXP_QGUARD2", "1");
    const miter::Dataset on = fit_ds(x, n);
    ASSERT_TRUE(on.two_view());
    for (std::size_t i = 0; i < n * kCols; ++i) {
        ASSERT_EQ(on.codes_col_major()[i], off.codes_col_major()[i]) << i;
    }
    for (std::size_t j = 0; j < 3; ++j) {
        EXPECT_FALSE(on.axis_quantizer(j).knots.empty()) << j;
        EXPECT_TRUE(off.quantizer(j).knots.empty()) << j;
        for (std::size_t i = 0; i < n; ++i) {
            ASSERT_EQ(on.axis_codes_data()[j * n + i], quant.codes_col_major()[j * n + i]) << j;
            ASSERT_EQ(on.bins_col_major()[j * n + i], quant.bins_col_major()[j * n + i]) << j;
        }
    }
    // The constant column has one view.
    EXPECT_TRUE(on.axis_quantizer(3).is_constant);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(on.axis_codes_data()[3 * n + i], on.codes_col_major()[3 * n + i]);
    }
    // The skewed column: the linear codes crush its bulk, the axis view does not.
    EXPECT_GT(on.binner(0).num_bins, off.binner(0).num_bins + 50U);

    // transform: the same two views for new rows.
    const auto x2 = make_x(500, 2U);
    const auto t_on = on.transform_numeric(x2.data(), 500, kCols, false, 1);
    const auto t_off = off.transform_numeric(x2.data(), 500, kCols, false, 1);
    const auto t_q = quant.transform_numeric(x2.data(), 500, kCols, false, 1);
    EXPECT_EQ(t_off.axis_codes_col_major.size(), 0U);
    ASSERT_EQ(t_on.axis_codes_col_major.size(), 500U * kCols);
    for (std::size_t i = 0; i < 500U * 3U; ++i) {
        ASSERT_EQ(t_on.codes_col_major[i], t_off.codes_col_major[i]) << i;
        ASSERT_EQ(t_on.axis_codes_col_major[i], t_q.codes_col_major[i]) << i;
        ASSERT_EQ(t_on.bins_col_major[i], t_q.bins_col_major[i]) << i;
    }
}

TEST(ExpQguard2, BadValueThrows) {
    const auto x = make_x(100, 3U);
    const ScopedEnv env("MITER_EXP_QGUARD2", "yes");
    EXPECT_THROW(fit_ds(x, 100), std::invalid_argument);
}

// Validation scores (codes path) = prediction from raw values (evaluator), the model JSON keeps
// the axis view, and an old-format model (no axis_quantizers) predicts as before.
TEST(ExpQguard2, ModelRoundTripAndParity) {
    const std::size_t n = 1500;
    const auto x = make_x(n, 4U);
    const auto y = make_y(x, n);
    const auto xv = make_x(600, 5U);
    const auto yv = make_y(xv, 600);

    // Off: the JSON has no axis_quantizers.
    {
        const miter::Dataset ds = fit_ds(x, n);
        const auto res = miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {},
                                            {}, sym_params(1));
        EXPECT_TRUE(res.model.axis_quantizers.empty());
        const std::string js = miter::model_to_json(res.model);
        EXPECT_EQ(js.find("axis_quantizers"), std::string::npos);
        const miter::Model back = miter::model_from_json(js);
        EXPECT_TRUE(back.axis_quantizers.empty());
        std::vector<double> p0(600);
        std::vector<double> p1(600);
        miter::Evaluator::predict_raw(res.model, xv.data(), 600, kCols, false, p0.data());
        miter::Evaluator::predict_raw(back, xv.data(), 600, kCols, false, p1.data());
        EXPECT_EQ(p0, p1);
    }

    const ScopedEnv env("MITER_EXP_QGUARD2", "1");
    const miter::Dataset ds = fit_ds(x, n);
    const miter::TransformedData vd = ds.transform_numeric(xv.data(), 600, kCols, false, 1);
    const auto res =
        miter::fit_booster(ds, miter::Objective::Regression, y, {}, &vd, yv, {}, sym_params(1));
    ASSERT_EQ(res.model.axis_quantizers.size(), kCols);
    EXPECT_FALSE(res.model.axis_quantizers[0].knots.empty());
    EXPECT_TRUE(res.model.quantizers[0].knots.empty());

    std::vector<double> pred(600);
    miter::Evaluator::predict_raw(res.model, xv.data(), 600, kCols, false, pred.data());
    double mse = 0.0;
    for (std::size_t i = 0; i < 600; ++i) {
        mse += (pred[i] - yv[i]) * (pred[i] - yv[i]);
    }
    mse /= 600.0;
    ASSERT_FALSE(res.valid_loss.empty());
    EXPECT_NEAR(res.valid_loss.back(), mse, 1e-9 * mse);

    const std::string js = miter::model_to_json(res.model);
    EXPECT_NE(js.find("axis_quantizers"), std::string::npos);
    const miter::Model back = miter::model_from_json(js);
    ASSERT_EQ(back.axis_quantizers.size(), kCols);
    std::vector<double> pred2(600);
    miter::Evaluator::predict_raw(back, xv.data(), 600, kCols, false, pred2.data());
    EXPECT_EQ(pred, pred2);
    EXPECT_EQ(miter::model_to_json(back), js);
}

// The two views give the same model at any thread count (the dataset's columns are fitted in
// parallel above 50k cells).
TEST(ExpQguard2, ThreadCountIndependent) {
    const std::size_t n = 15000; // n * kCols >= 50000: the parallel column fit runs at 4 threads
    const auto x = make_x(n, 6U);
    const auto y = make_y(x, n);
    const ScopedEnv env("MITER_EXP_QGUARD2", "1");
    std::vector<std::string> js;
    for (const int nj : {1, 4}) {
        miter::DataConfig cfg;
        cfg.n_jobs = nj;
        const miter::Dataset ds = miter::Dataset::fit_numeric(x.data(), n, kCols, false, cfg);
        auto res = miter::fit_booster(ds, miter::Objective::Regression, y, {}, nullptr, {}, {},
                                      sym_params(nj));
        res.model.params.n_jobs = 1; // the stored setting, not part of the fitted model
        js.push_back(miter::model_to_json(res.model));
    }
    EXPECT_EQ(js[0], js[1]);
}
