// MITER_EXP_BRD=core (research switch, off by default): the BRD v2.1 statistical core
// (src/core/exp_brd.hpp) against the prototype's own functions (notes/gemini_brd_v21/
// sim_brd_v21.py, sim_brd_v2.py, sim_audit_checks.py; reference values printed by them).
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <vector>

#include "core/exp_brd.hpp"

namespace eb = miter::exp_brd;

TEST(ExpBrdCore, HarmonicAndGumbel) {
    EXPECT_NEAR(eb::harmonic_H(1.0), 1.0, 1e-11);
    EXPECT_NEAR(eb::harmonic_H(7.3), 2.632022301909931, 1e-11);
    EXPECT_NEAR(eb::inv_harmonic_H(3.1), 11.959909512920373, 1e-7);
    EXPECT_NEAR(eb::harmonic_H(eb::inv_harmonic_H(4.0)), 4.0, 1e-8);
    EXPECT_DOUBLE_EQ(eb::inv_harmonic_capped(4.0, 5.0), 5.0); // H(5) = 2.28 < 4
    EXPECT_DOUBLE_EQ(eb::inv_harmonic_capped(0.7, 5.0), 1.0);
    // min(mean, median + 0.2107): an outlier permutation does not move the bar.
    EXPECT_NEAR(eb::robust_gumbel_u0({1.0, 2.0, 3.0, 10.0}), 2.7107027443198684, 1e-15);
    EXPECT_NEAR(eb::robust_gumbel_u0({1.0, 2.0, 3.0}), 2.0, 1e-15);
    EXPECT_NEAR(eb::robust_gumbel_u0({1.0, 5.0}), 3.0, 1e-15); // < 3 values: the mean
}

TEST(ExpBrdCore, SbbPosterior) {
    EXPECT_NEAR(eb::sbb_q(5.0, 12.0), 0.476431338702704, 1e-14);
    EXPECT_NEAR(eb::sbb_q(0.5, 12.0), 0.07692307692307693, 1e-15); // prior 1 / (1 + m_bar)
    EXPECT_DOUBLE_EQ(eb::sbb_q(200.0, 3.0), 1.0);
    EXPECT_LT(eb::sbb_q(3.0, 50.0), eb::sbb_q(3.0, 5.0)); // more tests, less belief
}

TEST(ExpBrdCore, WyCalibrationNullScale) {
    // Shadows whose maxima equal H(m) of m independent tests: m_eff ~ m, c_null ~ 1.
    std::vector<double> ac(8, eb::harmonic_H(20.0));
    const auto c = eb::wy_calibrate(ac, {}, 30.0, 0.0);
    EXPECT_NEAR(c.meff, 20.0, 1e-5);
    EXPECT_NEAR(c.c_null, 1.0, 1e-9);
    EXPECT_DOUBLE_EQ(c.m_obl_eff, 1.0);
    // An oblique family whose maxima are no larger than the axis ones pays nothing extra.
    std::vector<double> ob(8, eb::harmonic_H(20.0));
    const auto c2 = eb::wy_calibrate(ac, ob, 30.0, 24.0);
    EXPECT_NEAR(c2.m_obl_eff, 1.0, 1e-6);
    // ...an oblique search worth 4x the axis maxima pays m_obl_eff ~ 4.
    std::vector<double> ob4(8, eb::harmonic_H(80.0));
    const auto c3 = eb::wy_calibrate(ac, ob4, 30.0, 100.0);
    EXPECT_NEAR(c3.m_obl_eff, 4.0, 1e-4);
    // Pool cap: u0 cannot claim more tests than the pool holds.
    std::vector<double> big(8, 50.0);
    EXPECT_DOUBLE_EQ(eb::wy_calibrate(big, {}, 30.0, 0.0).meff, 30.0);
}

TEST(ExpBrdCore, StoreyMbar) {
    // All p-values large: pi0 = 1, no excess: m_bar = m_eff.
    std::vector<double> lp(20, std::log(0.9));
    EXPECT_NEAR(eb::storey_mbar(lp, 15.0), 15.0, 1e-12);
    // Half of them tiny: pi0 = (10 + 1) / (10 + 1) = 1, k_sig = 15 (0.5 - 0.01) = 7.35.
    for (int i = 0; i < 10; ++i) {
        lp[static_cast<std::size_t>(i)] = std::log(1e-6);
    }
    EXPECT_NEAR(eb::storey_mbar(lp, 15.0), 15.0 / (1.0 + 15.0 * 0.49), 1e-12);
    EXPECT_DOUBLE_EQ(eb::storey_mbar({}, 7.0), 7.0);
}

TEST(ExpBrdCore, KeepPrefixAndEbdq) {
    double best = 0.0;
    const double dev[5] = {2.0, -1.0, 3.0, -4.0, 0.5};
    EXPECT_EQ(eb::keep_prefix(dev, 5, best), 3U);
    EXPECT_DOUBLE_EQ(best, 4.0);
    const double neg[3] = {-1.0, -0.5, 0.2};
    EXPECT_EQ(eb::keep_prefix(neg, 3, best), 1U); // the least bad prefix, at least 1 level
    EXPECT_DOUBLE_EQ(best, -1.0);
    EXPECT_EQ(eb::keep_prefix(neg, 0, best), 0U);
    EXPECT_EQ(eb::ebdq_khat({}), 1U);
    EXPECT_EQ(eb::ebdq_khat({0.4, 0.9}), 1U);           // floor below 1 -> 1
    EXPECT_EQ(eb::ebdq_khat({7.9, 2.2, 5.5, 8.0}), 5U); // lower median 5.5
    EXPECT_EQ(eb::ebdq_khat({3.0, 1.0, 6.0}), 3U);
}

namespace {
void check_posterior(std::size_t K, const std::vector<double>& G, const std::vector<double>& H,
                     const std::vector<double>& He, const std::vector<double>& phi,
                     const std::vector<double>& c, double tr, const std::vector<double>& tm,
                     const std::vector<double>& ti, const std::vector<double>& want_pm,
                     const std::vector<double>& want_pp, const std::vector<double>& want_post) {
    const std::size_t L = std::size_t{1} << K;
    std::vector<double> pm(L);
    std::vector<double> pp(L);
    std::vector<double> post(L);
    eb::tree_posterior(K, G.data(), H.data(), He.data(), phi.data(), c.data(), 0.25, 1.0, tr,
                       tm.data(), ti.data(), pm.data(), pp.data(), post.data());
    for (std::size_t l = 0; l < L; ++l) {
        EXPECT_NEAR(pm[l], want_pm[l], 1e-10) << K << " pm " << l;
        EXPECT_NEAR(pp[l], want_pp[l], 1e-9) << K << " pp " << l;
        EXPECT_NEAR(post[l], want_post[l], 1e-10) << K << " post " << l;
    }
}
} // namespace

// additive_interaction_tree_posterior_v21(jeffreys_L, c_unit 1) with U = H (w_disp = 1, so the
// engine's phi = Var(g) / h is the prototype's phi) and L = 0.25 per row: main effects only, main
// effects plus interactions, interactions only.
TEST(ExpBrdCore, TreePosteriorMatchesPrototype) {
    check_posterior(
        2, {1.72792096032393, 4.1080907175057915, 1.6521853809169356, -6.515786158021805},
        {7.612966136188739, 9.619876081506362, 16.89864668876795, 9.365584454644903},
        {9.704985202647785, 9.752433708663622, 23.265322588193335, 11.885597778973692},
        {0.9945975747486382, 1.6826430551426066, 0.9547922439374674, 1.1802468342209773},
        {39.0, 7.0, 17.0, 17.0}, 0.3, {0.2, 0.1}, {0.0, 0.0},
        {-0.3103477125657657, 0.14339942140019046, 0.25771881635432287, -0.14885722989063557},
        {8.697760692332228, 8.980313062235595, 9.80148167618684, 10.86758716485215},
        {-0.2403969605870725, -0.07807678833620363, 0.023285061681632295, 0.18640629443295062});
    check_posterior(
        2, {0.9452669089676653, -2.613742207403737, -2.065317716959467, -12.207336913199278},
        {12.801809467381773, 15.114089482612304, 5.382219320598862, 2.9926392919952276},
        {14.561862196031523, 20.08234019043895, 6.895337877361934, 3.2171804047018684},
        {1.1489461862071808, 1.5039459478617805, 1.1341770099051918, 1.4497765989111746},
        {37.0, 38.0, 35.0, 28.0}, 0.3, {0.2, 0.1}, {0.05, 0.02},
        {-0.017221732519321173, 0.5095183807745708, 1.2653645849728112, 0.22318475354219472},
        {7.179436590952408, 6.650632473291643, 4.487702392230955, 5.885585635010931},
        {-0.04766744359416477, 0.2562792989295933, 0.7096954269539564, 1.2010014161654465});
    check_posterior(
        3,
        {10.204595606925913, -12.778325156570908, 2.090494233628894, -2.838848030639649,
         -2.2632464605522293, -1.0779858154488295, -10.099930645736254, -1.1596618882209473},
        {15.222388725365862, 4.046096358585261, 9.042107428921916, 11.301323287184546,
         9.7513043674552, 12.562374285886534, 15.281080171258884, 19.212810587049773},
        {17.38549902075859, 5.358138605053422, 12.18973734673466, 12.955389195913009,
         9.758569496368994, 18.676860447915345, 17.561026677320175, 22.229087379085144},
        {1.8375666056677358, 1.377744409836362, 1.2069644977727472, 1.6599155144732247,
         0.5455190114937067, 1.5604476434834353, 1.061365750217706, 0.6362790702563867},
        {25.0, 27.0, 22.0, 37.0, 37.0, 10.0, 25.0, 26.0}, 0.0, {0.0, 0.0, 0.0}, {0.04, 0.0, 0.03},
        {0.19507161748756047, -0.09106624263878037, 0.1258271252955618, 0.06031548692402065,
         0.12268517822870802, 0.15252908336100424, 0.06486028329163895, 0.1662069637428006},
        {18.828540608709027, 19.58723783956142, 18.825632524102, 19.042030183572788,
         22.127040642016635, 22.166046240653817, 21.97538837165835, 21.35836901028578},
        {-0.0664696574229092, 0.3190910902496321, 0.022013691694216866, 0.10648410227835428,
         0.17151931721682634, 0.11928489876675732, 0.28403426315902247, 0.0954353253472283});
}

// Scale invariance of the posterior: g -> a g, h -> a h (sample weights x a) leaves the leaf
// means and the phi-scaled precisions unchanged when phi and the unit information move with it.
TEST(ExpBrdCore, TreePosteriorWeightScaleInvariant) {
    const std::vector<double> G = {1.5, -2.0, 0.7, 3.1};
    const std::vector<double> H = {6.0, 9.0, 4.0, 7.0};
    const std::vector<double> phi = {1.1, 1.1, 1.1, 1.1};
    const std::vector<double> c = {20.0, 30.0, 15.0, 25.0};
    const std::vector<double> tm = {0.1, 0.05};
    const std::vector<double> ti = {0.02, 0.01};
    std::vector<double> pm(4), pp(4), post(4), pm2(4), pp2(4), post2(4);
    eb::tree_posterior(2, G.data(), H.data(), H.data(), phi.data(), c.data(), 0.25, 1.0, 0.2,
                       tm.data(), ti.data(), pm.data(), pp.data(), post.data());
    const double a = 10.0;
    std::vector<double> Ga(4), Ha(4);
    for (int i = 0; i < 4; ++i) {
        Ga[static_cast<std::size_t>(i)] = a * G[static_cast<std::size_t>(i)];
        Ha[static_cast<std::size_t>(i)] = a * H[static_cast<std::size_t>(i)];
    }
    // Var(g) / h scales by a; the variances tau^2 of leaf means do not move.
    std::vector<double> phia(4, a * 1.1);
    eb::tree_posterior(2, Ga.data(), Ha.data(), Ha.data(), phia.data(), c.data(), 0.25 * a, 1.0,
                       0.2, tm.data(), ti.data(), pm2.data(), pp2.data(), post2.data());
    for (std::size_t l = 0; l < 4; ++l) {
        EXPECT_NEAR(post[l], post2[l], 1e-12) << l;
        EXPECT_NEAR(pm[l], pm2[l], 1e-12) << l;
        EXPECT_NEAR(pp[l], pp2[l], 1e-9 * pp[l]) << l;
    }
}

TEST(ExpBrdCore, BernoulliMapMatchesPrototype) {
    // F_i = 1.3 sin(1.7 i), y_i = [i % 3 == 0]; reference: sim_audit_checks.exact_1d_bernoulli_map.
    std::vector<double> F(30);
    std::vector<double> y(30);
    for (std::size_t i = 0; i < 30; ++i) {
        F[i] = std::sin(1.7 * static_cast<double>(i)) * 1.3;
        y[i] = (i % 3 == 0) ? 1.0 : 0.0;
    }
    EXPECT_NEAR(eb::bernoulli_map(30, F.data(), y.data(), nullptr, 0.4, 2.5), -0.45334687707557064,
                1e-9);
    EXPECT_NEAR(eb::bernoulli_map(30, F.data(), y.data(), nullptr, -1.0, 0.01), -0.8184382552769253,
                1e-9);
    const double pm = 0.4;
    const double pp = 2.5;
    const double v = eb::bernoulli_map(30, F.data(), y.data(), nullptr, pm, pp);
    double grad = pp * (v - pm);
    for (std::size_t i = 0; i < 30; ++i) {
        grad += 1.0 / (1.0 + std::exp(-(F[i] + v))) - y[i];
    }
    EXPECT_NEAR(grad, 0.0, 1e-9);
    // Weights 2 = every row twice.
    std::vector<double> w(30, 2.0);
    std::vector<double> F2(60), y2(60);
    for (std::size_t i = 0; i < 30; ++i) {
        F2[2 * i] = F2[2 * i + 1] = F[i];
        y2[2 * i] = y2[2 * i + 1] = y[i];
    }
    EXPECT_NEAR(eb::bernoulli_map(30, F.data(), y.data(), w.data(), pm, pp),
                eb::bernoulli_map(60, F2.data(), y2.data(), nullptr, pm, pp), 1e-10);
    // Infinite precision: the prior mean.
    EXPECT_DOUBLE_EQ(eb::bernoulli_map(30, F.data(), y.data(), nullptr, pm,
                                       std::numeric_limits<double>::infinity()),
                     pm);
    // All rows y = 1, weak prior: a bounded step (50 logits at most).
    std::vector<double> ones(30, 1.0);
    const double vb = eb::bernoulli_map(30, F.data(), ones.data(), nullptr, 0.0, 1e-9);
    EXPECT_LE(vb, 50.0 + 1e-9);
    EXPECT_GT(vb, 10.0);
}

// EBDQ_WCNT_S (notes/brd_depth/wide/v2/README.md, cnt_rule.py). References: scipy.stats.norm.isf
// and cnt_rule.py's _khat on the same inputs (scratchpad core/wcnt_ref.py).
TEST(ExpBrdCore, NormIsfMatchesScipy) {
    EXPECT_NEAR(eb::norm_isf(0.4296239983254678), 0.17733151629338503, 1e-13);
    EXPECT_NEAR(eb::norm_isf(0.05), 1.6448536269514729, 1e-13);
    EXPECT_NEAR(eb::norm_isf(1e-3), 3.090232306167813, 1e-12);
    EXPECT_NEAR(eb::norm_isf(0.5), 0.0, 1e-14);
    EXPECT_NEAR(eb::norm_isf(0.9), -1.2815515655446004, 1e-13);
    EXPECT_NEAR(eb::norm_isf(1e-12), 7.034483825301131, 1e-10);
}

TEST(ExpBrdCore, EbdqwNoiseGivesKhatOne) {
    // Every depth's mean y exactly at its noise mean mu0(k): no depth passes, at any n, strict or
    // not.
    for (const std::size_t n : {1U, 5U, 50U, 5000U}) {
        double s[7];
        for (std::size_t k = 0; k < 7U; ++k) {
            s[k] = eb::kWcntMu0[k] * static_cast<double>(n);
        }
        EXPECT_EQ(eb::ebdqw_khat(s, n, eb::kWcntAlphaStrict, true), 1U);
        EXPECT_EQ(eb::ebdqw_khat(s, n, eb::kWcntAlphaBar, false), 1U);
    }
    EXPECT_EQ(eb::ebdqw_khat(nullptr, 0U, 0.05, true), 1U);
    // Half a null SD above mu0 at n = 200: the uncorrected level (z = 0.177) passes every depth,
    // the strict one (z ~ 4.4) none.
    double s[7];
    for (std::size_t k = 0; k < 7U; ++k) {
        const double mu = eb::kWcntMu0[k];
        s[k] = 200.0 * (mu + 0.5 * std::sqrt(mu * (1.0 - mu) / 200.0));
    }
    EXPECT_EQ(eb::ebdqw_khat(s, 200U, eb::kWcntAlphaBar, false), 8U);
    EXPECT_EQ(eb::ebdqw_khat(s, 200U, eb::kWcntAlphaStrict, true), 1U);
}

TEST(ExpBrdCore, EbdqwMatchesPrototype) {
    // 40 backed trees keeping 6 levels at q 0.99: both rules give 6.
    double deep[7] = {};
    for (std::size_t k = 2; k <= 6; ++k) {
        deep[k - 2] = 40.0 * 0.99;
    }
    EXPECT_EQ(eb::ebdqw_khat(deep, 40U, eb::kWcntAlphaBar, false), 6U);
    EXPECT_EQ(eb::ebdqw_khat(deep, 40U, eb::kWcntAlphaStrict, true), 6U);
    // 5 trees keeping 3 at q 0.6: WCNT 3, WCNT_S 1.
    double weak[7] = {5 * 0.6, 5 * 0.6, 0, 0, 0, 0, 0};
    EXPECT_EQ(eb::ebdqw_khat(weak, 5U, eb::kWcntAlphaBar, false), 3U);
    EXPECT_EQ(eb::ebdqw_khat(weak, 5U, eb::kWcntAlphaStrict, true), 1U);
    // 10 trees, keeps {1,2,4,3,1,5,2,2,8,1}, per-depth sums of q 1(keep >= k): WCNT 8, WCNT_S 1.
    double mixed[7] = {5.618767, 2.442439, 1.42997, 1.718882, 0.435818, 0.573321, 0.858554};
    EXPECT_EQ(eb::ebdqw_khat(mixed, 10U, eb::kWcntAlphaBar, false), 8U);
    EXPECT_EQ(eb::ebdqw_khat(mixed, 10U, eb::kWcntAlphaStrict, true), 1U);
}

// EBDQ_EMA (notes/ebdq_ema/README.md). References: ema_rule.py on the same sequence
// (notes/ebdq_ema/gtest_ref.py). The sequence grows only 3 levels after round 30 whatever K_ema is
// (the engine would grow K_ema levels): level 3 keeps its stale round-29 value, as an arithmetic
// check of the aging (a stale level's mean does not decay, its weight does).
TEST(ExpBrdCore, EbdqEmaMatchesPrototype) {
    EXPECT_NEAR(eb::ema_z(0.05, 2000U, 8U), 3.6344526332252127, 1e-12);
    EXPECT_NEAR(eb::ema_z(0.1, 100U, 6U), 2.894304053051429, 1e-12);
    eb::EmaDepth e;
    e.reset(6U, 0.1, 100U);
    struct Ref {
        std::size_t r;
        std::size_t k;
        double lcb[4];
    };
    const Ref refs[] = {
        {1U,
         4U,
         {1.8447242040737803, 1.6591197454898849, 0.47351528690598998, -4.5120891716779052}},
        {5U, 4U, {4.6232190642100264, 3.1446850973579128, 2.569157162104541, -1.5944345566950227}},
        {29U,
         4U,
         {5.2384880918224219, 3.7881985799734714, 3.3442577622312157, -0.89233013705913056}},
        {30U,
         4U,
         {5.2945567303791101, 3.7406410194131565, 3.3699365410036055, -0.80462553767257128}},
        {40U,
         4U,
         {-0.12579079787690062, -0.43776408925228005, 3.3699365410036055, -0.80462553767257139}},
        {60U,
         4U,
         {-0.94693270305086108, -1.0390293793980816, 3.3699365410036055, -0.80462553767257117}},
        {79U,
         4U,
         {-0.88940412279153958, -1.2115321212171115, 3.3699365410036037, -0.80462553767257106}},
    };
    std::size_t ri = 0;
    for (std::size_t r = 0; r < 80U; ++r) {
        e.advance(r);
        if (r == 0U) {
            EXPECT_EQ(e.khat(), 1U);
            EXPECT_TRUE(std::isinf(e.lcb(1)));
        }
        if (ri < std::size(refs) && refs[ri].r == r) {
            EXPECT_EQ(e.khat(), refs[ri].k) << "round " << r;
            for (std::size_t d = 0; d < 4U; ++d) {
                EXPECT_NEAR(e.lcb(d + 1U), refs[ri].lcb[d], 1e-9)
                    << "round " << r << " level " << d + 1U;
            }
            EXPECT_TRUE(std::isinf(e.lcb(5U)));
            ++ri;
        }
        std::vector<double> devs;
        if (r < 30U) {
            devs = {10.0, 6.0 + 0.5 * (static_cast<double>((r * 7U) % 5U) - 2.0),
                    5.0 - 0.3 * static_cast<double>((r * 3U) % 4U),
                    4.0 + 0.2 * static_cast<double>(r % 3U),
                    0.4 * (static_cast<double>(r % 5U) - 2.0)};
        } else {
            devs = {3.0, 0.3 * (static_cast<double>((r * 5U) % 7U) - 3.0) - 0.2,
                    0.25 * (static_cast<double>((r * 3U) % 5U) - 2.0) - 0.5};
        }
        for (std::size_t d = 0; d < devs.size(); ++d) {
            e.observe(d, devs[d], 0.8 + 0.05 * static_cast<double>(d));
        }
    }
    EXPECT_EQ(ri, std::size(refs));
}

TEST(ExpBrdCore, EbdqEmaNoiseAndDecay) {
    // Zero-mean level evidence (alternating +-1, c_null 1) on every level: K_ema stays 1.
    eb::EmaDepth e;
    e.reset(8U, 0.05, 2000U);
    for (std::size_t r = 0; r < 400U; ++r) {
        e.advance(r);
        EXPECT_EQ(e.khat(), 1U);
        for (std::size_t d = 0; d < 8U; ++d) {
            e.observe(d, ((r + d) % 2U == 0U) ? 1.0 : -1.0, 1.0);
        }
    }
    // A strong deep phase (levels 1..4 at +5) lifts K_ema to 5; when it ends (evidence back to
    // zero mean on every grown level) K_ema returns to 1 within a few 1/lr = 20 rounds.
    std::size_t lifted = 0U;
    std::size_t back = 0U;
    for (std::size_t r = 400U; r < 800U; ++r) {
        e.advance(r);
        const std::size_t k = e.khat();
        if (r < 500U && k == 5U && lifted == 0U) {
            lifted = r;
        }
        if (r >= 500U && k == 1U && back == 0U) {
            back = r;
        }
        for (std::size_t d = 0; d < 8U; ++d) {
            const double noise = ((r + d) % 2U == 0U) ? 1.0 : -1.0;
            e.observe(d, (r < 500U && d >= 1U && d <= 4U) ? 5.0 + noise : noise, 1.0);
        }
    }
    EXPECT_GT(lifted, 0U);
    EXPECT_LT(lifted, 420U);
    EXPECT_GT(back, 500U);
    EXPECT_LT(back, 560U);
}
