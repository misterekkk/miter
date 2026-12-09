// MITER_EXP_BRD=oblraw / obldual0 / oblnan0 (= oblfaith; research switch, off by default): piece 6
// of the BRD core port, oblique fidelity to the prototype (notes/miter_v2/PORT_CORE.md).
#include <miter/model.hpp>
#include <miter/params.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

#include "core/exp_obl.hpp"
#include "core/oblique.hpp"
#include "data/dataset.hpp"
#include "data/quantizer.hpp"
#include "model/oblique_route.hpp"

namespace eo = miter::exp_obl;

namespace {

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    (void)_putenv_s(key, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        (void)unsetenv(key); // NOLINT(concurrency-mt-unsafe)
    } else {
        (void)setenv(key, value, 1); // NOLINT(concurrency-mt-unsafe)
    }
#endif
}

class EnvGuard {
public:
    EnvGuard(const char* key, const char* value) : key_(key) {
        const char* old = std::getenv(key); // NOLINT(concurrency-mt-unsafe)
        had_ = old != nullptr;
        if (had_) {
            old_ = old;
        }
        set_env(key, value);
    }
    ~EnvGuard() { set_env(key_, had_ ? old_.c_str() : nullptr); }
    EnvGuard(const EnvGuard&) = delete;
    EnvGuard& operator=(const EnvGuard&) = delete;
    EnvGuard(EnvGuard&&) = delete;
    EnvGuard& operator=(EnvGuard&&) = delete;

private:
    const char* key_;
    bool had_ = false;
    std::string old_;
};

// Column-major n x 2: x0 lognormal(0, 2) (heavy right tail: the Q16 codes clip its top values at
// the 99.99 % quantile) with one outlier past the fence, x1 = 0.4 log(x0) + N(0, 1).
std::vector<double> skewed_pair(std::size_t n) {
    std::mt19937_64 rng(7);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x(2U * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double z = nd(rng);
        x[i] = std::exp(2.0 * z);
        x[n + i] = 0.4 * 2.0 * z + nd(rng);
    }
    x[0] = 1e6; // far past the 32 x bulk-width fence: its code saturates
    return x;
}

eo::WhitenRaw raw_of(const miter::Dataset& ds) {
    eo::WhitenRaw raw;
    const std::size_t nn = ds.n_num_features();
    raw.col.assign(nn, nullptr);
    raw.lo.assign(nn, 0.0);
    raw.scale.assign(nn, 0.0);
    for (std::size_t j = 0; j < nn; ++j) {
        const miter::Q16Quantizer& q = ds.quantizer(j);
        if (q.knots.empty() && !q.is_constant && q.scale > 0.0) {
            raw.col[j] = ds.raw_num_col(j);
            raw.lo[j] = q.lo;
            raw.scale[j] = q.scale;
        }
    }
    return raw;
}

} // namespace

// oblraw: on a skewed column the whitener's moments and correlation are the raw floats' (no Q16
// clip), mapped onto the code scale; the code-space weights w_j / sd_j then give w . z_raw on every
// row whose codes are not clipped, up to the codes' rounding. The clipped-code moments differ.
TEST(ExpOblFaith, RawScaleIdentitySkewedColumn) {
    const std::size_t n = 2000U;
    const std::vector<double> x = skewed_pair(n);
    const std::vector<std::uint32_t> elig = {0U, 1U};
    miter::Dataset plain = [&] {
        const EnvGuard g("MITER_EXP_BRD", nullptr);
        return miter::Dataset::fit_numeric(x.data(), n, 2U, true);
    }();
    EXPECT_EQ(plain.raw_num_col(0U), nullptr); // nothing kept without the switch
    const EnvGuard g("MITER_EXP_BRD", "obl,oblraw");
    const miter::Dataset ds = miter::Dataset::fit_numeric(x.data(), n, 2U, true);
    ASSERT_NE(ds.raw_num_col(0U), nullptr);
    ASSERT_NE(ds.raw_num_col(1U), nullptr);
    for (std::size_t i = 0; i < n; ++i) {
        ASSERT_EQ(ds.raw_num_col(0U)[i], x[i]);
    }
    const eo::WhitenRaw raw = raw_of(ds);
    eo::Whitener wh;
    wh.build(ds.codes_col_major().data(), n, 2U, elig, miter::kQ16SignedNanCode, 1, &raw);
    eo::Whitener whc; // today's: moments of the clipped codes
    whc.build(ds.codes_col_major().data(), n, 2U, elig, miter::kQ16SignedNanCode);

    double mu[2];
    double sd[2];
    for (int j = 0; j < 2; ++j) {
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            s += x[j * n + i];
        }
        mu[j] = s / static_cast<double>(n);
        double ss = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            ss += (x[j * n + i] - mu[j]) * (x[j * n + i] - mu[j]);
        }
        sd[j] = std::sqrt(ss / static_cast<double>(n));
        EXPECT_NEAR(wh.rmean[j], mu[j], 1e-12 * std::abs(mu[j]) + 1e-15) << j;
        EXPECT_NEAR(wh.rsd[j], sd[j], 1e-12 * sd[j]) << j;
        const miter::Q16Quantizer& q = ds.quantizer(static_cast<std::size_t>(j));
        EXPECT_NEAR(wh.sd[j], sd[j] * q.scale, 1e-9 * sd[j] * q.scale) << j;
        EXPECT_NEAR(wh.mean[j], (mu[j] - q.lo) * q.scale - 32768.0, 1e-6) << j;
    }
    double sxy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sxy += (x[i] - mu[0]) * (x[n + i] - mu[1]);
    }
    const double r = sxy / (static_cast<double>(n) * sd[0] * sd[1]);
    EXPECT_NEAR(wh.corr_of(0U, 1U), r, 1e-12);
    // The skewed column's clipped codes have a visibly different SD (the reason for oblraw).
    EXPECT_GT(std::abs(whc.sd[0] / wh.sd[0] - 1.0), 1e-3);

    // w . z_raw == sum_j (w_j / sd_j)(c_j - mean_j) on unclipped rows, within the code rounding.
    const double u[2] = {0.8, -0.6};
    const double R[4] = {1.0, wh.corr_of(0U, 1U), wh.corr_of(0U, 1U), 1.0};
    const double sdk[2] = {wh.sd[0], wh.sd[1]};
    double wz[2];
    double cw[2];
    eo::whiten_direction(R, u, 2, eo::kWhitenEps, eo::kEigenFloor, wz);
    eo::code_weights(R, u, 2, sdk, cw);
    const double tol = 0.5 * (std::abs(cw[0]) + std::abs(cw[1])) + 1e-9;
    std::size_t n_checked = 0U;
    for (std::size_t i = 0; i < n; ++i) {
        const std::int16_t c0 = ds.codes_col_major()[i];
        const std::int16_t c1 = ds.codes_col_major()[n + i];
        if (c0 <= -32768 || c0 >= 32766 || c1 <= -32768 || c1 >= 32766) {
            continue; // a clipped code: no raw-scale identity there
        }
        const double zdot = wz[0] * (x[i] - mu[0]) / sd[0] + wz[1] * (x[n + i] - mu[1]) / sd[1];
        const double cdot = cw[0] * (c0 - wh.mean[0]) + cw[1] * (c1 - wh.mean[1]);
        EXPECT_NEAR(cdot, zdot, tol) << i;
        ++n_checked;
    }
    // std::normal_distribution differs between libc++ and libstdc++, so the number of clipped rows
    // does too (a few to ~20 of 2000); the identity itself is the check, on almost all rows.
    EXPECT_GT(n_checked, n - n / 20U);
}

// obldual0: with MITER_EXP_QB=dual the dual copies (quantile codes) leave the oblique pool, and m
// counts the input features only.
TEST(ExpOblFaith, NoDualCopyInPool) {
    const std::size_t n = 3000U;
    std::mt19937_64 rng(11);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x(4U * n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = std::exp(3.0 * nd(rng)); // heavy tails: QB flags them for a dual copy
        x[n + i] = std::exp(3.0 * nd(rng));
        x[2U * n + i] = nd(rng);
        x[3U * n + i] = nd(rng);
    }
    const EnvGuard g("MITER_EXP_QB", "dual");
    const miter::Dataset ds = miter::Dataset::fit_numeric(x.data(), n, 4U, true);
    ASSERT_GT(ds.dual_source().size(), 0U) << "no dual copies: the test lost its subject";
    miter::Params params;
    params.m_mult = 4;
    miter::ObliqueScratch with;
    with.prepare(ds, params);
    bool has_dual = false;
    for (const std::uint32_t f : with.all_eligible_features) {
        has_dual = has_dual || f >= ds.n_input_features();
    }
    EXPECT_TRUE(has_dual);
    miter::ObliqueScratch without;
    without.exclude_dual = true;
    without.prepare(ds, params);
    EXPECT_EQ(without.all_eligible_features.size(), ds.n_input_features());
    for (const std::uint32_t f : without.all_eligible_features) {
        EXPECT_LT(f, ds.n_input_features());
    }
    EXPECT_EQ(without.max_m, 4U * 2U); // 4 ceil(sqrt(4))
    EXPECT_LT(without.max_m, with.max_m);
}

// oblnan0: a NaN input sits at its z = 0 code inside the projection; only all-NaN rows take the
// missing side. The fill code is the rounded code-scale mean.
TEST(ExpOblFaith, NanAtZeroRoute) {
    miter::Node nd;
    nd.kind = miter::NodeKind::Oblique;
    nd.oblique_k = 2U;
    nd.oblique_weights[0] = 3;
    nd.oblique_weights[1] = -2;
    nd.oblique_fill[0] = 10;
    nd.oblique_fill[1] = 20;
    nd.oblique_nan_fill = true;
    nd.threshold_i32 = 15;
    nd.nan_go_left = true;
    const std::int16_t nan = miter::kQ16SignedNanCode;
    const std::int16_t r1[3] = {nan, 5, 0}; // 3 * 10 - 2 * 5 = 20 >= 15: right
    const std::int16_t r2[3] = {nan, 8, 0}; // 30 - 16 = 14 < 15: left
    const std::int16_t r3[3] = {2, nan, 0}; // 6 - 40 = -34: left
    const std::int16_t r4[3] = {nan, nan, 0};
    EXPECT_FALSE(miter::oblique_fill_goes_left(nd, r1));
    EXPECT_TRUE(miter::oblique_fill_goes_left(nd, r2));
    EXPECT_TRUE(miter::oblique_fill_goes_left(nd, r3));
    EXPECT_TRUE(miter::oblique_fill_goes_left(nd, r4)); // all NaN: nan_go_left
    nd.nan_go_left = false;
    EXPECT_FALSE(miter::oblique_fill_goes_left(nd, r4));
    EXPECT_TRUE(miter::oblique_fill_goes_left(nd, r2)); // one NaN: nan_go_left plays no part

    // The fill code is the whitener's z = 0 point: z_of(fill) is within half a code of 0.
    const std::size_t n = 7U;
    const std::vector<std::int16_t> codes = {-100, 3, 50, nan, 1000, -7, 2};
    eo::Whitener wh;
    wh.build(codes.data(), n, 1U, {0U}, nan);
    const std::int16_t f = wh.nan_fill(0U);
    EXPECT_EQ(f, static_cast<std::int16_t>(std::floor(wh.mean[0] + 0.5)));
    EXPECT_LE(std::abs(wh.z_of(0U, f)) * wh.sd[0], 0.5);
    // Never the NaN code, even for a mean at the top of the range.
    eo::Whitener top;
    const std::vector<std::int16_t> hi = {32766, 32766, 32765};
    top.build(hi.data(), 3U, 1U, {0U}, nan);
    EXPECT_NE(top.nan_fill(0U), nan);
    EXPECT_LE(top.nan_fill(0U), 32766);
}
