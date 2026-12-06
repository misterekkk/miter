// exp/step research switches (src/core/exp_step.hpp): the paired-window z of MITER_EXP_ES=pz0 and
// the step rule of MITER_EXP_STEP=snr, the exact AUC and round pick of MITER_EXP_ESPICK=auc.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "core/exp_step.hpp"

namespace {

using miter::exp_step::AucPick;
using miter::exp_step::Ladder;
using miter::exp_step::PairedWindow;
using miter::exp_step::Probe;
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

// Brute force over all (positive, negative) pairs: 1 if the positive scores higher, 1/2 if tied.
double pairwise_auc(const std::vector<double>& s, const std::vector<double>& y,
                    const std::vector<double>& w) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        for (std::size_t j = 0; j < s.size(); ++j) {
            if (y[i] > 0.5 && y[j] < 0.5) {
                const double ww = (w.empty() ? 1.0 : w[i]) * (w.empty() ? 1.0 : w[j]);
                den += ww;
                num += ww * (s[i] > s[j] ? 1.0 : (s[i] == s[j] ? 0.5 : 0.0));
            }
        }
    }
    return num / den;
}

TEST(ExpStepTest, WeightedAucIsExactWithTiesAndWeights) {
    using miter::exp_step::weighted_auc;
    std::vector<std::pair<double, std::uint32_t>> buf;
    // Ties across classes (0.3, 0.7) and within a class (0.9).
    const std::vector<double> s{0.3, 0.3, 0.7, 0.1, 0.9, 0.9, 0.7, -2.0};
    const std::vector<double> y{1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
    const std::vector<double> w{1.0, 2.0, 0.5, 3.0, 1.0, 0.25, 1.5, 2.0};
    EXPECT_NEAR(weighted_auc(s.data(), s.size(), y, {}, buf), pairwise_auc(s, y, {}), 1e-15);
    EXPECT_NEAR(weighted_auc(s.data(), s.size(), y, w, buf), pairwise_auc(s, y, w), 1e-15);
    // Integer weights = repeated rows.
    const std::vector<double> wi{1.0, 2.0, 1.0, 3.0, 1.0, 1.0, 2.0, 1.0};
    std::vector<double> sr;
    std::vector<double> yr;
    for (std::size_t i = 0; i < s.size(); ++i) {
        for (int k = 0; k < static_cast<int>(wi[i]); ++k) {
            sr.push_back(s[i]);
            yr.push_back(y[i]);
        }
    }
    EXPECT_NEAR(weighted_auc(s.data(), s.size(), y, wi, buf),
                weighted_auc(sr.data(), sr.size(), yr, {}, buf), 1e-15);
    // Perfect, reversed and constant scores.
    const std::vector<double> y4{0.0, 0.0, 1.0, 1.0};
    const std::vector<double> up{1.0, 2.0, 3.0, 4.0};
    const std::vector<double> down{4.0, 3.0, 2.0, 1.0};
    const std::vector<double> flat(4, 0.5);
    EXPECT_EQ(weighted_auc(up.data(), 4U, y4, {}, buf), 1.0);
    EXPECT_EQ(weighted_auc(down.data(), 4U, y4, {}, buf), 0.0);
    EXPECT_EQ(weighted_auc(flat.data(), 4U, y4, {}, buf), 0.5);
    // Undefined: one class only, a class of zero weight, or a non-finite score.
    const std::vector<double> ones(4, 1.0);
    EXPECT_TRUE(std::isnan(weighted_auc(up.data(), 4U, ones, {}, buf)));
    const std::vector<double> w0{0.0, 0.0, 1.0, 1.0};
    EXPECT_TRUE(std::isnan(weighted_auc(up.data(), 4U, y4, w0, buf)));
    const std::vector<double> bad{1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0};
    EXPECT_TRUE(std::isnan(weighted_auc(bad.data(), 4U, y4, {}, buf)));
}

TEST(ExpStepTest, AucPickKeepsTheEarliestBestAndSkipsUndefined) {
    AucPick p(100U);
    EXPECT_EQ(p.stride(), 1U);
    EXPECT_EQ(p.best_round(), 0U);
    p.add(1U, std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(p.best_round(), 0U);
    p.add(2U, 0.7);
    p.add(3U, 0.8);
    p.add(4U, 0.8); // tie: the earlier round stays
    p.add(5U, 0.79);
    EXPECT_EQ(p.best_round(), 3U);
    EXPECT_EQ(p.best_auc(), 0.8);
    // The schedule: every round up to kRowsPerRound validation rows, then every ceil(n / k)-th.
    EXPECT_EQ(AucPick(AucPick::kRowsPerRound).stride(), 1U);
    EXPECT_EQ(AucPick(AucPick::kRowsPerRound + 1U).stride(), 2U);
    const AucPick q(5U * AucPick::kRowsPerRound);
    EXPECT_TRUE(q.is_eval_round(10U));
    EXPECT_FALSE(q.is_eval_round(11U));
}

TEST(ExpStepTest, ProbeWindowSchedule) {
    Probe off(0);
    EXPECT_FALSE(off.on());
    EXPECT_FALSE(off.should_start(100, 300));
    Probe p(4);
    // Patience 300: the probe starts after ceil(300 / 4) = 75 rounds without a new best ...
    EXPECT_FALSE(p.should_start(74, 300));
    EXPECT_TRUE(p.should_start(75, 300));
    EXPECT_FALSE(p.should_start(300, 300));
    // ... and searches the remaining 225 rounds' travel in ceil(225 / 4) = 57 rounds at 4x.
    p.start(120, 75, 300);
    EXPECT_TRUE(p.active());
    EXPECT_EQ(p.start_rounds(), 120U);
    EXPECT_EQ(p.saved_since(), 75);
    EXPECT_EQ(p.multiple(), 4.0);
    int rounds = 0;
    bool done = false;
    while (!done) {
        ++rounds;
        done = p.tick();
    }
    EXPECT_EQ(rounds, 57);
    // A probe that found a new best: no second probe until a new best at the fit's own step.
    Probe q(4);
    q.start(10, 75, 300);
    q.found();
    EXPECT_FALSE(q.active());
    EXPECT_FALSE(q.should_start(80, 300));
    q.new_best();
    EXPECT_TRUE(q.should_start(80, 300));
    EXPECT_EQ(q.probes(), 1U);
    EXPECT_EQ(q.found_count(), 1U);
}

TEST(ExpStepTest, LadderTravelAndRollback) {
    Ladder l(true, 0.05, 8);
    EXPECT_DOUBLE_EQ(l.eta(), 0.4);
    EXPECT_FALSE(l.at_base());
    l.after_round(true);  // tau 8, best
    l.after_round(false); // tau 16
    l.after_round(false); // tau 24
    EXPECT_DOUBLE_EQ(l.since_best(), 16.0);
    EXPECT_EQ(l.best_effective(), 8U);
    l.rollback_and_halve(1U);
    EXPECT_DOUBLE_EQ(l.eta(), 0.2);
    EXPECT_DOUBLE_EQ(l.since_best(), 0.0);
    EXPECT_EQ(l.lr().size(), 1U);
    l.rollback_and_halve(1U);
    l.rollback_and_halve(1U);
    EXPECT_TRUE(l.at_base());
    EXPECT_EQ(l.eta(), 0.05); // exact: halvings of a power-of-2 multiple
    EXPECT_EQ(l.halvings(), 3U);
    Ladder off(false, 0.05, 8);
    EXPECT_TRUE(off.at_base());
    EXPECT_EQ(off.eta(), 0.05);
}

} // namespace
