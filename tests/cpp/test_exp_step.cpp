// exp/step research switches (src/core/exp_step.hpp): the paired-window z of MITER_EXP_ES=pz0 and
// the step rule of MITER_EXP_STEP=snr.
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <vector>

#include "core/exp_step.hpp"

namespace {

using miter::exp_step::PairedWindow;
using miter::exp_step::StepController;
using miter::exp_step::StepMode;

TEST(ExpStepTest, PairedZ) {
    PairedWindow pw;
    pw.init({});
    const std::vector<float> before{1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> same = before;
    EXPECT_EQ(pw.z(before, same), 0.0);
    const std::vector<float> shifted{0.5F, 1.5F, 2.5F, 3.5F};
    EXPECT_TRUE(std::isinf(pw.z(before, shifted)));
    // d = (1, -1, 2, 0): mean 0.5, sd sqrt(5/3), z = 0.5 / (sd / 2).
    const std::vector<float> now{0.0F, 3.0F, 1.0F, 4.0F};
    EXPECT_NEAR(pw.z(before, now), 0.5 / (std::sqrt(5.0 / 3.0) / 2.0), 1e-12);
    // Unit weights give the unweighted z.
    const std::vector<double> w(4, 1.0);
    PairedWindow pww;
    pww.init(std::span<const double>(w));
    EXPECT_NEAR(pww.z(before, now), pw.z(before, now), 1e-12);
}

TEST(ExpStepTest, BufferIsBoundedAndFindsTheWindowStart) {
    PairedWindow pw;
    pw.init({});
    const std::vector<float> l(3, 1.0F);
    std::size_t added = 0U;
    for (std::size_t r = 1; r <= 5000U; ++r) {
        if (pw.is_checkpoint(r)) {
            pw.add(r, l);
            ++added;
        }
    }
    EXPECT_GT(added, PairedWindow::kMax);
    const PairedWindow::Checkpoint* c = pw.at_or_before(2500U);
    ASSERT_NE(c, nullptr);
    EXPECT_LE(c->round, 2500U);
    EXPECT_GT(c->round, 2000U); // spacing stays a small share of the window
    pw.drop_before(4000U);
    const PairedWindow::Checkpoint* d = pw.at_or_before(4000U);
    ASSERT_NE(d, nullptr);
    EXPECT_EQ(pw.at_or_before(d->round - 1U), nullptr);
}

TEST(ExpStepTest, SnrRuleGrowsOnSignalAndShrinksOnNoise) {
    StepController s(StepMode::Snr, 0.05, nullptr);
    // Clean signal (S = T): the step doubles once, to the 2 x base bound.
    for (int t = 0; t < 100; ++t) {
        s.after_round(static_cast<std::size_t>(t + 1), 1.0, 1.0, 0.0);
    }
    EXPECT_DOUBLE_EQ(s.eta(), 0.1);
    // Pure noise (S = 0): halves down to base / 16 and stays.
    for (int t = 0; t < 5000; ++t) {
        s.after_round(static_cast<std::size_t>(t + 1), 0.0, 1.0, 0.0);
    }
    EXPECT_DOUBLE_EQ(s.eta(), 0.05 / 16.0);
    // Signal share between eta/2 and eta: unchanged.
    StepController k(StepMode::Snr, 0.05, nullptr);
    for (int t = 0; t < 400; ++t) {
        k.after_round(static_cast<std::size_t>(t + 1), 0.04, 1.0, 0.0);
    }
    EXPECT_DOUBLE_EQ(k.eta(), 0.05);
    EXPECT_EQ(k.history().size(), 400U);
}

TEST(ExpStepTest, OffKeepsTheBaseRate) {
    StepController s(StepMode::Off, 0.07, nullptr);
    EXPECT_FALSE(s.active());
    EXPECT_FALSE(s.wants_stats());
    s.after_round(1U, 0.0, 1.0, std::numeric_limits<double>::quiet_NaN());
    EXPECT_DOUBLE_EQ(s.eta(), 0.07);
    EXPECT_TRUE(s.history().empty());
}

} // namespace
