// MITER_EXP_HUBER (src/core/objective.hpp): the robust scale (1.4826 MAD, mean-absolute-deviation
// fallback) and the Huber / pseudo-Huber gradients with IRLS hessians, against numpy references.
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

#include "core/objective.hpp"

namespace {

using miter::RobustReg;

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

const std::vector<double> kY{0.1, -0.4, 0.3, 12.0, -0.2, 0.5, -7.0, 0.0};

// numpy: r = y - 0; 1.4826 * median(|r - median(r)|) = 0.51891, delta = 1.345 x that.
TEST(ExpHuberTest, ScaleIsMad) {
    const std::vector<double> s(kY.size(), 0.0);
    std::vector<double> buf;
    EXPECT_NEAR(miter::robust_residual_scale(s, kY, buf), 0.51891, 1e-12);
    // Shifting scores and targets together changes nothing.
    std::vector<double> s2(kY.size(), 3.0);
    std::vector<double> y2 = kY;
    for (double& v : y2) {
        v += 3.0;
    }
    EXPECT_NEAR(miter::robust_residual_scale(s2, y2, buf), 0.51891, 1e-12);
}

TEST(ExpHuberTest, ScaleFallsBackWhenMadIsZero) {
    // MAD = 0 (five of seven tie): sqrt(pi / 2) x mean |r - median| (numpy 0.8952243837967859).
    const std::vector<double> y{1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 5.0};
    const std::vector<double> s(y.size(), 0.0);
    std::vector<double> buf;
    EXPECT_NEAR(miter::robust_residual_scale(s, y, buf), 0.8952243837967859, 1e-12);
    const std::vector<double> c(5, 2.0);
    const std::vector<double> s0(5, 0.0);
    EXPECT_EQ(miter::robust_residual_scale(s0, c, buf), 0.0);
}

TEST(ExpHuberTest, HuberMatchesNumpy) {
    const std::vector<double> s(kY.size(), 0.0);
    std::vector<float> g(kY.size());
    std::vector<float> h(kY.size());
    std::vector<double> buf;
    const double delta =
        miter::apply_robust_regression(RobustReg::Huber, s, kY, {}, g.data(), h.data(), buf);
    EXPECT_NEAR(delta, 0.6979339499999999, 1e-12);
    const std::vector<float> g_ref{
        -0.1F, 0.4F, -0.3F, -0.6979339718818665F, 0.2F, -0.5F, 0.6979339718818665F, 0.0F};
    const std::vector<float> h_ref{
        1.0F, 1.0F, 1.0F, 0.058161161839962006F, 1.0F, 1.0F, 0.09970484673976898F, 1.0F};
    for (std::size_t i = 0; i < kY.size(); ++i) {
        EXPECT_FLOAT_EQ(g[i], g_ref[i]) << i;
        EXPECT_FLOAT_EQ(h[i], h_ref[i]) << i;
        if (h[i] > 0.0F && g[i] != 0.0F) {
            // IRLS: g / h is the raw (negated) residual.
            EXPECT_NEAR(g[i] / h[i], -kY[i], 1e-5 * (1.0 + std::abs(kY[i]))) << i;
        }
    }
}

TEST(ExpHuberTest, PseudoHuberMatchesNumpy) {
    const std::vector<double> s(kY.size(), 0.0);
    std::vector<float> g(kY.size());
    std::vector<float> h(kY.size());
    std::vector<double> buf;
    (void)miter::apply_robust_regression(RobustReg::PseudoHuber, s, kY, {}, g.data(), h.data(),
                                         buf);
    const std::vector<float> g_ref{
        -0.0989890769124031F, 0.34704408049583435F,  -0.27561673521995544F, -0.6967564821243286F,
        0.19226177036762238F, -0.40645983815193176F, 0.6944904923439026F,   0.0F};
    const std::vector<float> h_ref{
        0.9898908138275146F, 0.8676102161407471F, 0.9187225103378296F,  0.05806304141879082F,
        0.9613088965415955F, 0.8129196763038635F, 0.09921292960643768F, 1.0F};
    for (std::size_t i = 0; i < kY.size(); ++i) {
        EXPECT_FLOAT_EQ(g[i], g_ref[i]) << i;
        EXPECT_FLOAT_EQ(h[i], h_ref[i]) << i;
    }
}

TEST(ExpHuberTest, WeightsScaleGradAndHess) {
    const std::vector<double> s(kY.size(), 0.0);
    const std::vector<double> w{2.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.25, 1.0};
    std::vector<float> g(kY.size());
    std::vector<float> h(kY.size());
    std::vector<float> g1(kY.size());
    std::vector<float> h1(kY.size());
    std::vector<double> buf;
    (void)miter::apply_robust_regression(RobustReg::Huber, s, kY, w, g.data(), h.data(), buf);
    (void)miter::apply_robust_regression(RobustReg::Huber, s, kY, {}, g1.data(), h1.data(), buf);
    for (std::size_t i = 0; i < kY.size(); ++i) {
        EXPECT_FLOAT_EQ(g[i], static_cast<float>(w[i] * static_cast<double>(g1[i]))) << i;
        EXPECT_FLOAT_EQ(h[i], static_cast<float>(w[i] * static_cast<double>(h1[i]))) << i;
    }
}

TEST(ExpHuberTest, ZeroScaleLeavesSquaredGradients) {
    const std::vector<double> y(6, 4.0);
    const std::vector<double> s(6, 1.0);
    std::vector<float> g(6, 7.0F);
    std::vector<float> h(6, 7.0F);
    std::vector<double> buf;
    EXPECT_EQ(miter::apply_robust_regression(RobustReg::Huber, s, y, {}, g.data(), h.data(), buf),
              0.0);
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(g[i], 7.0F);
        EXPECT_EQ(h[i], 7.0F);
    }
}

TEST(ExpHuberTest, EnvParsing) {
    set_env("MITER_EXP_HUBER", nullptr);
    EXPECT_EQ(miter::robust_reg_from_env(), RobustReg::Off);
    set_env("MITER_EXP_HUBER", "0");
    EXPECT_EQ(miter::robust_reg_from_env(), RobustReg::Off);
    set_env("MITER_EXP_HUBER", "hub");
    EXPECT_EQ(miter::robust_reg_from_env(), RobustReg::Huber);
    set_env("MITER_EXP_HUBER", "phub");
    EXPECT_EQ(miter::robust_reg_from_env(), RobustReg::PseudoHuber);
    set_env("MITER_EXP_HUBER", "huber");
    EXPECT_THROW((void)miter::robust_reg_from_env(), std::invalid_argument);
    set_env("MITER_EXP_HUBER", nullptr);
}

} // namespace
