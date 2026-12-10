// MITER_EXP_BRD (research switch, off by default): pieces of the BRD v2.1 prototype
// (notes/gemini_brd_v21/) ported to the engine. Mirrors of the prototype's unit tests
// (unit_tests_v21.py): the self-concordant gain sc_2ll and the factor of 2 of the SMALLH quadratic
// form in EBCAT's DerSimonian-Laird Q (Test 3 / §6.2), the empirical-Bayes classification phi
// (Test 2), and the sandwich floor of a binary categorical's child (Test 4).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "core/categorical.hpp"
#include "core/exp_noise.hpp"
#include "core/histogram.hpp"
#include "core/rng.hpp"
#include "core/symmetric_internal.hpp"

namespace en = miter::exp_noise;

// sc_2ll is Newton's G^2 / H for a small step and for squared loss (R = 0), scales with (G, H)
// -> (c G, c H) (weights), and is twice the secant quadratic form G^2 / H~ for a large step.
TEST(ExpBrd, ScTwoLlLimits) {
    EXPECT_EQ(en::sc_2ll(3.0, 2.0, 0.0), 4.5);
    EXPECT_EQ(en::sc_2ll(3.0, 0.0, 1.0), 0.0);
    // x = 1e-3: G^2 / H within O(x).
    EXPECT_NEAR(en::sc_2ll(1e-3, 1.0, 1.0) / 1e-6, 1.0, 1e-3);
    for (const double c : {0.25, 4.0, 1000.0}) {
        EXPECT_NEAR(en::sc_2ll(c * 2.7, c * 0.01, 1.0) / (c * en::sc_2ll(2.7, 0.01, 1.0)), 1.0,
                    1e-14)
            << c;
    }
    // Ratio to the secant quadratic form G^2 / sec_h: 1 at small x, rising toward 2 (it is
    // 2 (1 + 1/x - 1/log(1 + x)) for large x).
    double prev = 0.0;
    for (const double x : {1e-3, 1.0, 10.0, 1e3, 1e6}) {
        const double H = 1.0;
        const double G = x * H; // R = 1
        const double ratio = en::sc_2ll(G, H, 1.0) / (G * G / en::sec_h(G, H, 1.0));
        EXPECT_GE(ratio, 1.0 - 1e-9) << x;
        EXPECT_LE(ratio, 2.0) << x;
        EXPECT_GT(ratio, prev) << x;
        prev = ratio;
    }
    EXPECT_GT(prev, 1.85);
    // The smoothness floor G^2 / max(H, L) only acts where it is the larger.
    EXPECT_GE(en::sc_2ll(5.0, 1e-6, 1.0, 1.0), 25.0);
}

// The SMALLH factor of 2 (BRD v2.1 §6.2) in the real EBCAT statistic: two bins G = +-a with
// the same h have leaf mean m = 0, W = h~, df = 1, so tau^2 = (D - v) / h~ and D = 2 a^2 / h~
// (secant quadratic form) or 2 sc_2ll(a, h) (catsc). At a confidently wrong x = R a / h the
// first is about half the second.
TEST(ExpBrd, CatscSmallhAnovaFactor) {
    for (const double x : {1e-2, 1.0, 100.0, 1e4}) {
        std::vector<miter::HistBin> bins(2);
        const double h = 0.05;
        const double a = x * h;
        bins[0] = miter::HistBin{a, h, 10};
        bins[1] = miter::HistBin{-a, h, 10};
        const double hs = en::sec_h(a, h, 1.0);
        double vl = 1.0;
        double m0 = 1.0;
        double m1 = 1.0;
        const double t_plain =
            miter::ebcat_tau2(bins.data(), 1U, 2U, 2U, nullptr, 1.0, &m0, &vl, 1.0, 0.0, false);
        const double t_sc =
            miter::ebcat_tau2(bins.data(), 1U, 2U, 2U, nullptr, 1.0, &m1, &vl, 1.0, 0.0, true);
        EXPECT_EQ(m0, 0.0);
        EXPECT_EQ(m1, 0.0);
        const double d_plain = 2.0 * a * a / hs;
        const double d_sc = 2.0 * en::sc_2ll(a, h, 1.0);
        EXPECT_NEAR(t_plain, std::max((d_plain - 1.0) / hs, 0.0), 1e-9 * (1.0 + t_plain)) << x;
        EXPECT_NEAR(t_sc, std::max((d_sc - 1.0) / hs, 0.0), 1e-9 * (1.0 + t_sc)) << x;
        if (x >= 100.0) {
            // The quadratic form is about half: 2 (1 + 1/x - 1/log(1 + x)) = 1.59 at x = 100,
            // 1.78 at x = 1e4.
            const double want = (x >= 1e4) ? 1.75 : 1.5;
            EXPECT_GT(d_sc / d_plain, want) << x;
            EXPECT_GT(t_sc, want * t_plain) << x;
        }
        if (x <= 1e-2) {
            EXPECT_NEAR(d_sc / d_plain, 1.0, 1e-2) << x;
        }
    }
}

// catsc only acts under SMALLH (sh_r > 0): bit-identical otherwise; and it keeps SMALLH's taming
// of a confidently wrong bin (the plain-H statistic was ~80x larger, ExpNoise.SecantEbcatTau2).
TEST(ExpBrd, CatscKeepsSmallhTaming) {
    std::vector<miter::HistBin> bins(8);
    for (std::size_t b = 0; b < 7; ++b) {
        bins[b].c = 30;
        bins[b].h = 30.0 * 0.21;
        bins[b].g = (b % 2 == 0) ? 0.6 : -0.6;
    }
    bins[7].c = 3;
    bins[7].h = 3.0 * 0.004 * 0.996;
    bins[7].g = 3.0 * (0.004 - 1.0);
    double m = 0.0;
    const double t_plain = miter::ebcat_tau2(bins.data(), 1U, 8U, 8U, nullptr, 1.0, &m);
    EXPECT_EQ(miter::ebcat_tau2(bins.data(), 1U, 8U, 8U, nullptr, 1.0, &m, nullptr, 0.0, 0.0, true),
              t_plain);
    const double t_sec =
        miter::ebcat_tau2(bins.data(), 1U, 8U, 8U, nullptr, 1.0, &m, nullptr, 1.0, 0.0, false);
    const double t_sc =
        miter::ebcat_tau2(bins.data(), 1U, 8U, 8U, nullptr, 1.0, &m, nullptr, 1.0, 0.0, true);
    EXPECT_GT(t_sc, t_sec);
    EXPECT_LT(t_sc, 0.1 * t_plain);
}

namespace {

// Binary rows at score F with labels drawn at probability q (q = p: calibrated): g = p - y,
// h = p (1 - p), in `n_lv` leaves.
void bernoulli_rows(std::size_t n, std::size_t n_lv, double flip, std::vector<float>& g,
                    std::vector<float>& h, std::vector<miter::LeafId>& leaf) {
    miter::CounterRng rng(7U, 1U, 2U, 3U, 4U);
    g.resize(n);
    h.resize(n);
    leaf.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto l = static_cast<miter::LeafId>(i % n_lv);
        const double p = 0.15 + 0.7 * static_cast<double>(l) / static_cast<double>(n_lv);
        // flip < 0: calibrated labels; else near-separable labels (y = [p > 0.5]) with the model at
        // p, wrong on a share `flip`.
        double y = 0.0;
        const double u = rng.next_uniform01();
        if (flip < 0.0) {
            y = (u < p) ? 1.0 : 0.0;
        } else {
            y = (p > 0.5) ? 1.0 : 0.0;
            if (u < flip) {
                y = 1.0 - y;
            }
        }
        g[i] = static_cast<float>(p - y);
        h[i] = static_cast<float>(p * (1.0 - p));
        leaf[i] = l;
    }
}

} // namespace

// BRD phi (prototype Test 2): calibrated labels give phi ~ 1 (times Var(g) / h), and leaves the
// model already separates give a small phi, not pulled back to 1 (no max(1, .) floor, no fixed
// pseudocount drag); skipped rows are left out.
TEST(ExpBrd, EbVarPhi) {
    std::vector<float> g;
    std::vector<float> h;
    std::vector<miter::LeafId> leaf;
    bernoulli_rows(20000U, 4U, -1.0, g, h, leaf);
    const double phi_cal =
        en::eb_var_phi(g.size(), g.data(), h.data(), leaf.data(), nullptr, 4U, 1.0, 2.0);
    EXPECT_NEAR(phi_cal, 1.0, 0.05);
    // Var(g) / h = 1/2 (miter's softmax units): phi in the engine's units is the data's
    // Var(g) / h either way (here 1, i.e. twice the softmax nominal); only the prior's target
    // moves, which 20000 rows outweigh.
    EXPECT_NEAR(en::eb_var_phi(g.size(), g.data(), h.data(), leaf.data(), nullptr, 4U, 0.5, 2.0),
                phi_cal, 1e-2);
    bernoulli_rows(4000U, 4U, 0.01, g, h, leaf);
    const double phi_sep =
        en::eb_var_phi(g.size(), g.data(), h.data(), leaf.data(), nullptr, 4U, 1.0, 2.0);
    EXPECT_LT(phi_sep, 0.6);
    EXPECT_GT(phi_sep, 1e-4);
    // Skipped rows: the same as the fit on the kept rows alone.
    std::vector<std::uint8_t> skip(g.size(), 0U);
    std::vector<float> g2;
    std::vector<float> h2;
    std::vector<miter::LeafId> l2;
    for (std::size_t i = 0; i < g.size(); ++i) {
        skip[i] = (i % 3 == 0) ? 1U : 0U;
        if (skip[i] == 0U) {
            g2.push_back(g[i]);
            h2.push_back(h[i]);
            l2.push_back(leaf[i]);
        }
    }
    EXPECT_EQ(en::eb_var_phi(g.size(), g.data(), h.data(), leaf.data(), skip.data(), 4U, 1.0, 2.0),
              en::eb_var_phi(g2.size(), g2.data(), h2.data(), l2.data(), nullptr, 4U, 1.0, 2.0));
    // No usable leaf: the nominal phi.
    EXPECT_EQ(en::eb_var_phi(1U, g.data(), h.data(), leaf.data(), nullptr, 1U, 0.5, 2.0), 0.5);
}

// BRD phi's prior, exactly (audit W1 mutation "kappa ignored"): a 2-leaf, 6-row level, the
// independent computation of S, U, V_S, n_eff and (n_eff phi_raw + kappa) / (n_eff + kappa).
TEST(ExpBrd, EbVarPhiKappaExact) {
    const std::vector<float> g = {0.7F, -0.2F, 0.4F, -0.6F, 0.1F, 0.3F};
    const std::vector<float> h = {0.21F, 0.16F, 0.24F, 0.24F, 0.09F, 0.21F};
    const std::vector<miter::LeafId> leaf = {0, 0, 0, 1, 1, 1};
    double S = 0.0;
    double U = 0.0;
    double mu[2] = {};
    for (std::uint8_t l = 0; l < 2; ++l) {
        double G = 0.0;
        double H = 0.0;
        double H2 = 0.0;
        for (std::size_t i = 0; i < 6; ++i) {
            if (leaf[i] == l) {
                G += g[i];
                H += h[i];
                H2 += static_cast<double>(h[i]) * h[i];
            }
        }
        mu[l] = G / H;
        U += H - H2 / H;
    }
    for (std::size_t i = 0; i < 6; ++i) {
        const double r = g[i] - static_cast<double>(h[i]) * mu[leaf[i]];
        S += r * r;
    }
    const double phi_raw = S / U;
    double vs = 0.0;
    for (std::size_t i = 0; i < 6; ++i) {
        const double r = g[i] - static_cast<double>(h[i]) * mu[leaf[i]];
        const double e = r * r - phi_raw * h[i];
        vs += e * e;
    }
    const double n_eff = U * U / (vs + 1.0);
    for (const double kappa : {0.0, 2.0, 50.0}) {
        EXPECT_NEAR(en::eb_var_phi(6U, g.data(), h.data(), leaf.data(), nullptr, 2U, 1.0, kappa),
                    (n_eff * phi_raw + kappa) / (n_eff + kappa), 1e-12)
            << kappa;
    }
    // A small level: the prior visibly pulls phi_raw toward 1.
    EXPECT_GT(std::fabs(en::eb_var_phi(6U, g.data(), h.data(), leaf.data(), nullptr, 2U, 1.0, 2.0) -
                        phi_raw),
              0.01);
}

// BRD sparsebin (prototype Test 4, q_snd): the exact sandwich histogram is sum over a unit's rows
// of (g_i - h_i mu_l)^2 with mu_l = G_l / H_l; a one-row binary category of a confidently wrong row
// then gets Q >= g^2, so its child's spike (G^2 - H~ phi) / (H~ + lambda) is floored to <= 0.
TEST(ExpBrd, SandwichHistExactAndFloorsOneRowSpike) {
    const std::vector<float> g = {0.996F, -0.3F, 0.2F, 0.5F, -0.4F, 0.1F};
    const std::vector<float> h = {0.004F, 0.21F, 0.16F, 0.25F, 0.24F, 0.09F};
    const std::vector<miter::LeafId> leaf = {0, 0, 0, 1, 1, 1};
    const std::vector<std::uint8_t> col = {1, 0, 0, 0, 1, 1};
    double lg[2] = {};
    double lh[2] = {};
    for (std::size_t i = 0; i < 6; ++i) {
        lg[leaf[i]] += g[i];
        lh[leaf[i]] += h[i];
    }
    std::vector<miter::HistBin> qh(2 * 2);
    for (auto& b : qh) {
        b.g = 7.0; // the Q channel's own field is left alone
        b.h = 99.0;
    }
    miter::sym_detail::snd_build_qhist(col.data(), nullptr, 6U, true, leaf.data(), g.data(),
                                       h.data(), lg, lh, 2U, 2U, qh.data());
    double want[4] = {};
    for (std::size_t i = 0; i < 6; ++i) {
        const double e = g[i] - static_cast<double>(h[i]) * (lg[leaf[i]] / lh[leaf[i]]);
        want[leaf[i] * 2U + col[i]] += e * e;
    }
    for (std::size_t k = 0; k < 4; ++k) {
        EXPECT_NEAR(qh[k].h, want[k], 1e-12) << k;
        EXPECT_EQ(qh[k].g, 7.0);
    }
    // The one-row child (leaf 0, bin 1): pooled noise H~ phi far below g^2; the floor lifts it.
    const double g1 = 0.996;
    const double h1 = 0.004;
    const double phi = 1.0;
    const double hs = en::sec_h(g1, h1, 1.0, 0.25);
    EXPECT_GT((g1 * g1 - hs * phi) / (hs + 1.0), 0.3);
    const double e1 = g1 - h1 * (lg[0] / lh[0]);
    EXPECT_NEAR(qh[1].h, e1 * e1, 1e-7);
    EXPECT_LE((g1 * g1 - std::max(hs * phi, qh[1].h)) / (hs + 1.0), 0.02);
}

// EBCAT's DerSimonian-Laird tau2 under SMALLH: with catsc a confidently wrong bin's D term is its
// sc_2ll (about twice the secant quadratic form), so tau2 rises; without SMALLH (sh_r = 0) the
// switch changes nothing.
TEST(ExpBrd, EbcatTau2CatscRaisesTau) {
    const std::vector<miter::HistBin> bins = {
        {40.0, 1.0, 50}, {-40.0, 1.0, 50}, {0.5, 10.0, 50}, {-0.5, 10.0, 50}};
    double m = 0.0;
    const double t_plain =
        miter::ebcat_tau2(bins.data(), 1U, 4U, 4U, nullptr, 1.0, &m, nullptr, 1.0, 0.25, false);
    const double t_sc =
        miter::ebcat_tau2(bins.data(), 1U, 4U, 4U, nullptr, 1.0, &m, nullptr, 1.0, 0.25, true);
    EXPECT_GT(t_plain, 0.0);
    EXPECT_GT(t_sc, 1.5 * t_plain);
    const double v_leaf = 1.0;
    EXPECT_GT(
        miter::ebcat_tau2(bins.data(), 1U, 4U, 4U, nullptr, 1.0, &m, &v_leaf, 1.0, 0.25, true),
        1.5 * miter::ebcat_tau2(bins.data(), 1U, 4U, 4U, nullptr, 1.0, &m, &v_leaf, 1.0, 0.25,
                                false));
    EXPECT_EQ(
        miter::ebcat_tau2(bins.data(), 1U, 4U, 4U, nullptr, 1.0, &m, nullptr, 0.0, 0.0, true),
        miter::ebcat_tau2(bins.data(), 1U, 4U, 4U, nullptr, 1.0, &m, nullptr, 0.0, 0.0, false));
}

// BRD phi under SMALLH (audit W1 Issue 2): phi is per raw hessian unit, so the pooled noise is
// H phi with the raw H (UgNoise::q_raw_h); the secant H~ stays in the denominator only. Without
// the flag the engine's SMALLH form H~ phi is kept.
TEST(ExpBrd, PhiQUsesRawHessian) {
    const double phi[1] = {0.8};
    miter::sym_detail::UgNoise pq;
    pq.phi = phi;
    pq.sh_r = 1.0;
    const double g[1] = {30.0};
    const double h[1] = {2.0};
    const std::int32_t c[1] = {40};
    const double q[1] = {50.0};
    const double lam = 1.0;
    const double hs = en::sec_h(30.0, 2.0, 1.0);
    ASSERT_GT(hs, 4.0); // x = 15: H~ well above H
    double out = 0.0;
    miter::sym_detail::ugain_parent_scores(g, h, c, q, 1U, lam, &out, &pq);
    EXPECT_NEAR(out, (900.0 - hs * 0.8) / (hs + lam), 1e-12);
    pq.q_raw_h = true;
    miter::sym_detail::ugain_parent_scores(g, h, c, q, 1U, lam, &out, &pq);
    EXPECT_NEAR(out, (900.0 - 2.0 * 0.8) / (hs + lam), 1e-12);
    EXPECT_NEAR(miter::sym_detail::ug_child_q(&pq, 0U, 30.0, 2.0, 40, 50.0), 1.6, 1e-12);
    pq.q_raw_h = false;
    EXPECT_NEAR(miter::sym_detail::ug_child_q(&pq, 0U, 30.0, 2.0, 40, 50.0), hs * 0.8, 1e-12);
}
