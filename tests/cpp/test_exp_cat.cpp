// MITER_EXP_BRD=catanova (piece 4b): parity of exp_cat::cat_anova with the prototype's fixed
// categorical ANOVA-EB (Gemini 2026-12-10 fix A2: notes/gemfix/proto/e2patch.py
// eval_cat_v21_patched for R > 0, the original eval_cat_v21 at R = 0). Reference values:
// notes/miter_v2/portcat/cat_ref.py on the same splitmix64 inputs.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "core/exp_cat.hpp"

namespace {

struct Rng {
    std::uint64_t s;
    std::uint64_t next() {
        s += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = s;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    double unif() { return static_cast<double>(next() >> 11U) * (1.0 / 9007199254740992.0); }
};

struct CaseDef {
    std::uint64_t seed;
    std::size_t nl;
    std::size_t nb;
    double R;
    double alpha;
    double main;
    double inter;
    double k4;
    std::int32_t min_c;
    double zf;
};

struct Data {
    std::vector<double> hg, hh, hu, hL;
    std::vector<std::int32_t> hc;
    std::vector<double> lg, lh, lu, lL, phi;
    std::vector<std::int32_t> lc;
};

Data make(const CaseDef& c) {
    Rng r{c.seed};
    const std::size_t nl = c.nl;
    const std::size_t nb = c.nb;
    Data d;
    d.hg.assign(nl * nb, 0.0);
    d.hh.assign(nl * nb, 0.0);
    d.hu.assign(nl * nb, 0.0);
    d.hL.assign(nl * nb, 0.0);
    d.hc.assign(nl * nb, 0);
    std::vector<double> eb(nb);
    for (std::size_t b = 0; b < nb; ++b) {
        eb[b] = c.main * (2.0 * r.unif() - 1.0);
    }
    std::vector<double> elb(nl * nb);
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            elb[l * nb + b] = c.inter * (2.0 * r.unif() - 1.0);
        }
    }
    if (c.main == 0.0 && c.inter > 0.0) {
        for (std::size_t b = 0; b < nb; ++b) {
            double m = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                m += elb[l * nb + b];
            }
            m /= static_cast<double>(nl);
            for (std::size_t l = 0; l < nl; ++l) {
                elb[l * nb + b] -= m;
            }
        }
    }
    d.phi.resize(nl);
    for (std::size_t l = 0; l < nl; ++l) {
        d.phi[l] = 0.6 + 0.8 * r.unif();
    }
    const double lconst = (c.R > 0.0) ? 0.25 : 1.0;
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            if (r.unif() < c.zf) {
                continue;
            }
            const int cnt = 4 + static_cast<int>(r.unif() * 20.0);
            const double hpr = (c.R > 0.0) ? (0.1 + 0.15 * r.unif()) : 1.0;
            const double h = cnt * hpr;
            const double noise = (2.0 * r.unif() - 1.0) * std::sqrt(3.0 * h * d.phi[l] / c.alpha);
            const std::size_t i = l * nb + b;
            d.hg[i] = -h * (eb[b] + elb[i]) + noise;
            d.hh[i] = h;
            d.hc[i] = cnt;
        }
    }
    d.lg.assign(nl, 0.0);
    d.lh.assign(nl, 0.0);
    d.lu.assign(nl, 0.0);
    d.lL.assign(nl, 0.0);
    d.lc.assign(nl, 0);
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = l * nb + b;
            d.hu[i] = d.hh[i] / c.alpha;
            d.hL[i] = d.hc[i] * lconst;
            d.lg[l] += d.hg[i];
            d.lh[l] += d.hh[i];
            d.lu[l] += d.hu[i];
            d.lL[l] += d.hL[i];
            d.lc[l] += d.hc[i];
        }
    }
    return d;
}

miter::exp_cat::AnovaOut run(const CaseDef& c, const Data& d, bool svd = true) {
    miter::exp_cat::AnovaIn in;
    in.n_leaves = c.nl;
    in.nb = c.nb;
    in.hg = d.hg.data();
    in.hh = d.hh.data();
    in.hu = d.hu.data();
    in.hL = d.hL.data();
    in.hc = d.hc.data();
    in.leaf_g = d.lg.data();
    in.leaf_h = d.lh.data();
    in.leaf_u = d.lu.data();
    in.leaf_L = d.lL.data();
    in.leaf_c = d.lc.data();
    in.phi = d.phi.data();
    in.R = c.R;
    in.min_c = c.min_c;
    in.use_svd = svd;
    in.kappa4 = c.k4;
    in.lim = 32;
    return miter::exp_cat::cat_anova(in);
}

struct Expect {
    bool none;
    bool gated;
    double lp;
    std::vector<int> mask;
    double T, nu;
    int s;
    double W, W_int, c_tot, c_main;
};

const CaseDef kCases[] = {
    {11, 1, 6, 1.0, 1.0, 2.0, 0.0, 0.0, 3, 0.0},   {17, 1, 5, 1.0, 1.0, 0.0, 0.0, 0.0, 3, 0.0},
    {12, 4, 8, 1.0, 1.0, 0.6, 0.5, 0.0, 3, 0.15},  {15, 4, 7, 0.5, 2.0, 0.0, 1.2, 0.0, 2, 0.0},
    {14, 2, 9, 0.0, 1.0, 0.7, 0.3, 0.7, 3, 0.1},   {15, 4, 6, 0.0, 1.0, 0.0, 0.0, 0.0, 3, 0.0},
    {16, 8, 12, 1.0, 1.5, 0.5, 0.4, 0.0, 4, 0.25},
};

// python3 notes/miter_v2/portcat/cat_ref.py
const Expect kExpect[] = {
    {false,
     false,
     -1.3712092606508759,
     {0, 0, 1, 1, 0, 1},
     0.21738313053382974,
     1.3293603402577518,
     1,
     6.2673235610753597,
     0,
     4.4890824961747393,
     4.4890824961747393},
    {false, true, -0.46712740872407532, {}, 0, 0, 0, 0, 0, 0, 0},
    {false,
     false,
     -3.1382977183207683,
     {0, 1, 1, 1, 1, 0, 0, 1},
     3.6168702578530429,
     3.6580030644353658,
     4,
     15.347723386519361,
     11.182703909946202,
     16.501396316870789,
     14.119584440181386},
    {false,
     false,
     -5.6866362277070115,
     {0, 0, 0, 1, 0, 0, 1},
     4.0327223642176229,
     1.9075742229472634,
     4,
     16.29473411548058,
     12.118327161654078,
     24.174601119374813,
     0.1867174729106936},
    {false,
     false,
     -11.146724023505554,
     {0, 0, 0, 0, 1, 0, 0, 1, 1},
     25.451441437390891,
     2.6549281339058517,
     2,
     45.395737200615251,
     21.621948150012589,
     30.26532407284251,
     30.070365458112331},
    {false,
     false,
     0,
     {1, 1, 1, 1, 0, 0},
     0.0010024769300854552,
     3.7628109043508271,
     4,
     73.262108596989577,
     54.887032864714321,
     9.2077593163112077,
     0.16023194885469347},
    {false,
     false,
     -1.031122622137175,
     {0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1},
     0.71396083075330674,
     5.0548078274228532,
     8,
     46.97708914664306,
     40.940378287103357,
     16.995268090309978,
     10.549387402655396},
};

void expect_near(double got, double want, const char* what, std::size_t ci) {
    EXPECT_NEAR(got, want, 1e-9 * std::max(1.0, std::fabs(want))) << what << " case " << ci;
}

TEST(ExpCat, MatchesFixedPrototype) {
    for (std::size_t ci = 0; ci < sizeof(kCases) / sizeof(kCases[0]); ++ci) {
        const Data d = make(kCases[ci]);
        const auto o = run(kCases[ci], d);
        const Expect& e = kExpect[ci];
        ASSERT_EQ(o.none, e.none) << ci;
        ASSERT_EQ(o.gated, e.gated) << ci;
        expect_near(o.lp, e.lp, "lp", ci);
        if (e.gated) {
            continue;
        }
        // Every partition is reached from both ends of the order (prefix t from one end = the
        // complement of prefix C - t from the other), so an exact tie in T_shr is broken by
        // rounding: the same partition with left and right swapped is the same split.
        ASSERT_EQ(o.left.size(), e.mask.size()) << ci;
        bool same = true;
        bool comp = true;
        for (std::size_t b = 0; b < e.mask.size(); ++b) {
            same = same && static_cast<int>(o.left[b]) == e.mask[b];
            comp = comp && static_cast<int>(o.left[b]) == 1 - e.mask[b];
        }
        EXPECT_TRUE(same || comp) << "mask case " << ci;
        expect_near(o.T, e.T, "T", ci);
        expect_near(o.nu, e.nu, "nu", ci);
        EXPECT_EQ(o.s, e.s) << ci;
        expect_near(o.W, e.W, "W", ci);
        expect_near(o.W_int, e.W_int, "W_int", ci);
        expect_near(o.c_tot, e.c_tot, "c_tot", ci);
        expect_near(o.c_main, e.c_main, "c_main", ci);
    }
}

TEST(ExpCat, InteractionOnlyUsesSvdOrder) {
    // Case 3: per-leaf category effects that cancel over the leaves: tau_a^2 = 0, tau_g^2 > 0.
    const Data d = make(kCases[3]);
    const auto o = run(kCases[3], d);
    EXPECT_TRUE(o.svd);
    EXPECT_EQ(o.tau_a2, 0.0);
    EXPECT_GT(o.tau_g2, 0.0);
    const auto o2 = run(kCases[3], d, false);
    EXPECT_FALSE(o2.svd);
    EXPECT_EQ(o2.lp, o.lp); // the ANOVA's p-value does not depend on the order
}

TEST(ExpCat, FixA2DoesNotHalfTheStatistic) {
    // Fix A2: Q_a sums the exact self-concordant 2LL 2 H ((1 + x) log(1 + x) - x), x = R |G| / H;
    // the buggy secant form G^2 / H~ = H x log(1 + x) falls to half of it as x grows (at x = 4:
    // 1 / 1.26). One leaf, two equal bins of opposite sign, no smoothness cap in the way.
    const std::size_t nb = 2U;
    const double hg[2] = {-4.0 * 25.0, 4.0 * 25.0};
    const double hh[2] = {25.0, 25.0};
    const double hL[2] = {1e6, 1e6};
    const std::int32_t hc[2] = {100, 100};
    const double lg = 0.0;
    const double lh = 50.0;
    const double lL = 2e6;
    const std::int32_t lc = 200;
    const double phi = 1.0;
    miter::exp_cat::AnovaIn in;
    in.n_leaves = 1U;
    in.nb = nb;
    in.hg = hg;
    in.hh = hh;
    in.hu = hh;
    in.hL = hL;
    in.hc = hc;
    in.leaf_g = &lg;
    in.leaf_h = &lh;
    in.leaf_u = &lh;
    in.leaf_L = &lL;
    in.leaf_c = &lc;
    in.phi = &phi;
    in.R = 1.0;
    const auto o = miter::exp_cat::cat_anova(in);
    const double x = 4.0;
    const double sc = 2.0 * 25.0 * ((1.0 + x) * std::log1p(x) - x);
    EXPECT_NEAR(o.q_a, 2.0 * sc, 1e-9 * sc);
    const double secant = 2.0 * (100.0 * 100.0) / (25.0 * x / std::log1p(x));
    EXPECT_GT(o.q_a, 1.25 * secant);
}

} // namespace
