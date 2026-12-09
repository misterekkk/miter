// MITER_EXP_BRD=regfaith (= ksmyth, welch, pbox; research switch, off by default): piece 3 of the
// BRD core port, the prototype's regression noise (src/core/exp_brd.hpp).
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <random>
#include <vector>

#include "core/exp_brd.hpp"

namespace eb = miter::exp_brd;

namespace {

// L leaves of n rows each, unit hessians: KsLeaf sums of residuals drawn by `draw` times `scale`,
// leaf l's noise SD (1 + 0.3 l).
template <class Draw>
std::vector<eb::KsLeaf> leaves(std::size_t L, std::size_t n, double scale, Draw draw) {
    std::vector<eb::KsLeaf> out(L);
    for (std::size_t l = 0; l < L; ++l) {
        std::vector<double> g(n);
        double G = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            g[i] = scale * (1.0 + 0.3 * static_cast<double>(l)) * draw();
            G += g[i];
        }
        const double mu = G / static_cast<double>(n);
        eb::KsLeaf& x = out[l];
        x.cnt = static_cast<double>(n);
        x.H = static_cast<double>(n);
        x.H2 = static_cast<double>(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double r = g[i] - mu;
            x.S += r * r;
            x.A2 += r * r;
            x.A4 += r * r * r * r;
        }
    }
    return out;
}

} // namespace

// y -> 1000 y: every phi scales by 1e6, d0 and kappa4 do not change.
TEST(ExpRegFaith, KsmythScaleInvariant) {
    std::mt19937_64 rng(3);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::mt19937_64 rng2(3);
    std::normal_distribution<double> nd2(0.0, 1.0);
    const auto a = leaves(8U, 30U, 1.0, [&] { return nd(rng); });
    const auto b = leaves(8U, 30U, 1000.0, [&] { return nd2(rng2); });
    double pa[8];
    double pb[8];
    double ka = 0.0;
    double kb = 0.0;
    const double da = eb::ksmyth_fit(8U, a.data(), pa, &ka);
    const double db = eb::ksmyth_fit(8U, b.data(), pb, &kb);
    EXPECT_NEAR(ka, kb, 1e-9 * (1.0 + ka));
    if (std::isinf(da)) {
        EXPECT_TRUE(std::isinf(db));
    } else {
        EXPECT_NEAR(da, db, 1e-8 * da);
    }
    for (int l = 0; l < 8; ++l) {
        EXPECT_NEAR(pb[l], 1e6 * pa[l], 1e-8 * 1e6 * pa[l]) << l;
    }
}

// Heavy tails (Student t3): the pooled kurtosis is large (Gaussian: near 0), so d* = d_eff / (1 +
// kappa4 / 2) shrinks and each leaf's phi leans on the prior more; every phi stays positive and
// at least 1e-4 phi_bar, and lies between the leaf's own s2 and the prior s0^2.
TEST(ExpRegFaith, KsmythHeavyTailT3) {
    std::mt19937_64 rng(5);
    std::student_t_distribution<double> t3(3.0);
    std::normal_distribution<double> nd(0.0, 1.0);
    const auto heavy = leaves(16U, 60U, 1.0, [&] { return t3(rng); });
    const auto gauss = leaves(16U, 60U, 1.0, [&] { return nd(rng); });
    double ph[16];
    double pg[16];
    double kh = 0.0;
    double kg = 0.0;
    (void)eb::ksmyth_fit(16U, heavy.data(), ph, &kh);
    (void)eb::ksmyth_fit(16U, gauss.data(), pg, &kg);
    EXPECT_GT(kh, 1.0);
    EXPECT_LT(kg, 0.6);
    double s_tot = 0.0;
    double u_tot = 0.0;
    for (const auto& x : heavy) {
        s_tot += x.S;
        u_tot += x.H - x.H2 / x.H;
    }
    const double phi_bar = s_tot / u_tot;
    for (int l = 0; l < 16; ++l) {
        EXPECT_GE(ph[l], 1e-4 * phi_bar) << l;
        EXPECT_TRUE(std::isfinite(ph[l])) << l;
    }
}

// The one-outlier cut (Welch floor): a child of one row g = 100 in a parent of mean 0.1 scores
// T = G^2 / H against nu = Q_floor / H with T / nu <= 1.05 (without the floor, nu = phi = 1:
// T / nu = 1e4). Two rows, one an outlier: T / nu = 1. Clean children keep the model's noise.
TEST(ExpRegFaith, WelchSingleOutlierBound) {
    const double g = 100.0;
    const double q1 = eb::welch_floor_q(g, 1.0, 1.0, g * g, 0.1);
    EXPECT_LE((g * g / 1.0) / (q1 / 1.0), 1.05);
    const double q2 = eb::welch_floor_q(100.0, 2.0, 2.0, 100.0 * 100.0 + 0.0, 0.1);
    EXPECT_NEAR((100.0 * 100.0 / 2.0) / (q2 / 2.0), 1.0, 1e-12);
    // 30 rows of unit noise around a mean of 2: the floor is H * s2 ~ 30, below a strong signal's
    // G^2.
    std::mt19937_64 rng(9);
    std::normal_distribution<double> nd(0.0, 1.0);
    double G = 0.0;
    double Q = 0.0;
    for (int i = 0; i < 30; ++i) {
        const double v = 2.0 + nd(rng);
        G += v;
        Q += v * v;
    }
    const double qf = eb::welch_floor_q(G, 30.0, 30.0, Q, 0.0);
    EXPECT_GT(qf, 10.0);
    EXPECT_LT(qf, 60.0);
    EXPECT_GT(G * G / qf, 30.0);
}

// Pitman-Box: va = 1 at kappa4 = 0 and for fewer than three used categories; > 1 for heavy tails
// with unbalanced categories, equal to the closed form.
TEST(ExpRegFaith, PitmanBoxFactor) {
    const double nc[5] = {50.0, 5.0, 0.0, 3.0, 42.0};
    EXPECT_EQ(eb::pitman_box_va(nc, 5U, 0.0), 1.0);
    const double two[3] = {10.0, 0.0, 7.0};
    EXPECT_EQ(eb::pitman_box_va(two, 3U, 4.0), 1.0);
    const double inv = 1.0 / 50 + 1.0 / 5 + 1.0 / 3 + 1.0 / 42 - 7.0 / 100.0;
    EXPECT_NEAR(eb::pitman_box_va(nc, 5U, 4.0), 1.0 + 4.0 * inv / 6.0, 1e-15);
}

// ksmyth against the prototype (fit_level_noise_v21, regression, "ksmyth"; reference values from
// notes/miter_v2/core_fid/p6/ks_ref.py): six leaves of 5..30 rows, t4 noise, unit hessians.
TEST(ExpRegFaith, KsmythMatchesPrototype) {
    const std::vector<double> g = {
        -0.38259589495735874, 0.8254511713816544,  -0.32273016187578374, 0.12120804294529783,
        0.14403424253768965,  2.8382783572402883,  -0.561136361885687,   0.23327028486685641,
        0.2955015679846195,   -2.1005403532157447, -0.7416003835526335,  1.012288949155206,
        -0.5528176498455588,  1.436590929645784,   -0.8519899193357926,  0.5009476505565269,
        0.25236844266427144,  0.07774218556999202, -0.5893589371140976,  2.523557425141088,
        1.5524473497832172,   0.8485328301700883,  -0.34193985188427256, -0.3474182758554575,
        -0.3342652337610067,  2.7711964475873914,  -6.058619820842625,   0.516091929766434,
        -0.4577825058972609,  0.31470307299194145, -1.6186822076495764,  0.1379118047493657,
        -1.0207981981676866,  2.409326918301174,   1.0074203790329839,   1.8353806066195637,
        3.5213678228945,      1.3932619332013458,  1.1752703427218814,   1.5991170580962992,
        -1.0999553982696015,  1.2529989702496638,  1.4128651500138099,   5.274489237104646,
        3.746746315258852,    3.5601576921274285,  -5.544120241275029,   -0.48526909789362227,
        1.073466293437192,    -1.0190403856152404, 2.2649684342137255,   3.8588438662246247,
        2.0575356393011246,   1.9809067420859918,  0.8632891494062434,   5.241285501775607,
        0.6086306404692929,   0.4869538352968308,  1.8127830830427478,   -0.9564317758348222,
        1.0062398484904533,   -3.3389260087692127, 1.1093029788253064,   -1.637820463668457,
        0.04584690000519731,  3.4429587382353137,  1.3166220046974064,   11.407252169394445,
        -5.3073891040404355,  -6.378920760773846,  4.422217392002204,    0.28045969480341837,
        2.016606162673102,    4.070282674396761,   0.7190179980666626,   1.5263547953563872,
        1.5115413144516054,   -0.4174924929998991, 0.5481619961280548,   -0.2939129932491258,
        1.4833771244589729,   1.7557918160586445,  1.0515463962081428};
    const std::size_t n_l[6] = {5U, 9U, 14U, 3U, 30U, 22U};
    std::vector<eb::KsLeaf> lv(6U);
    std::size_t at = 0U;
    for (std::size_t l = 0; l < 6U; ++l) {
        double G = 0.0;
        for (std::size_t i = 0; i < n_l[l]; ++i) {
            G += g[at + i];
        }
        const double mu = G / static_cast<double>(n_l[l]);
        lv[l].cnt = lv[l].H = lv[l].H2 = static_cast<double>(n_l[l]);
        for (std::size_t i = 0; i < n_l[l]; ++i) {
            const double r = g[at + i] - mu;
            lv[l].S += r * r;
            lv[l].A2 += r * r;
            lv[l].A4 += r * r * r * r;
        }
        at += n_l[l];
    }
    double phi[6];
    const double d0 = eb::ksmyth_fit(6U, lv.data(), phi);
    EXPECT_NEAR(d0, 3.707916854867413, 1e-9);
    const double want[6] = {1.8856696164397375, 2.329907322772044, 3.6361849132424227,
                            2.3379349936742866, 4.14130171523965,  9.795154371599033};
    for (int l = 0; l < 6; ++l) {
        EXPECT_NEAR(phi[l], want[l], 1e-9 * want[l]) << l;
    }
}
