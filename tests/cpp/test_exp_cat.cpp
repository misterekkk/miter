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

#include "core/exp_brd.hpp"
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

// Issue #36: the engine's histogram build never writes an empty leaf's cells, so they hold stale
// (thread-count dependent) values. cat_anova reads an empty leaf's (leaf_c <= 0) cells as zeros.
// Cases 2, 3, 4, 6 with an empty leaf inserted at position 1 whose cells hold garbage; reference:
// python3 notes/catfair/cat_ref_empty.py (the prototype on the same leaf with zero cells).
Data with_garbage_leaf(const Data& d, std::size_t nb) {
    Data e = d;
    const auto ins = [nb](auto& v, auto fill) {
        v.insert(v.begin() + static_cast<std::ptrdiff_t>(nb), nb, fill);
    };
    ins(e.hg, 0.0);
    ins(e.hh, 0.0);
    ins(e.hu, 0.0);
    ins(e.hL, 0.0);
    ins(e.hc, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        const std::size_t i = nb + b; // leaf 1
        e.hg[i] = -37.5 + 3.0 * static_cast<double>(b);
        e.hh[i] = 11.0 + static_cast<double>(b);
        e.hu[i] = e.hh[i];
        e.hL[i] = 9.0;
        e.hc[i] = 17 + static_cast<std::int32_t>(b);
    }
    e.lg.insert(e.lg.begin() + 1, 0.0);
    e.lh.insert(e.lh.begin() + 1, 0.0);
    e.lu.insert(e.lu.begin() + 1, 0.0);
    e.lL.insert(e.lL.begin() + 1, 0.0);
    e.lc.insert(e.lc.begin() + 1, 0);
    e.phi.insert(e.phi.begin() + 1, 1.0);
    return e;
}

TEST(ExpCat, EmptyLeafCellsReadAsZeros) {
    const std::size_t pick[] = {2U, 3U, 4U, 6U};
    const Expect want[] = {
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
         -1.031122622137175,
         {0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1},
         0.71396083075330685,
         5.0548078274228532,
         8,
         46.97708914664306,
         40.940378287103357,
         16.995268090309978,
         10.549387402655396},
    };
    for (std::size_t k = 0; k < 4U; ++k) {
        CaseDef c = kCases[pick[k]];
        const Data e = with_garbage_leaf(make(c), c.nb);
        c.nl += 1U;
        const auto o = run(c, e);
        const Expect& w = want[k];
        const std::size_t ci = pick[k];
        ASSERT_EQ(o.none, w.none) << ci;
        ASSERT_EQ(o.gated, w.gated) << ci;
        expect_near(o.lp, w.lp, "lp", ci);
        ASSERT_EQ(o.left.size(), w.mask.size()) << ci;
        bool same = true;
        bool comp = true;
        for (std::size_t b = 0; b < w.mask.size(); ++b) {
            same = same && static_cast<int>(o.left[b]) == w.mask[b];
            comp = comp && static_cast<int>(o.left[b]) == 1 - w.mask[b];
        }
        EXPECT_TRUE(same || comp) << "mask case " << ci;
        expect_near(o.T, w.T, "T", ci);
        expect_near(o.nu, w.nu, "nu", ci);
        EXPECT_EQ(o.s, w.s) << ci;
        expect_near(o.W, w.W, "W", ci);
        expect_near(o.W_int, w.W_int, "W_int", ci);
        expect_near(o.c_tot, w.c_tot, "c_tot", ci);
        expect_near(o.c_main, w.c_main, "c_main", ci);
        // The same garbage leaf but zero cells gives the identical result (bit for bit).
        Data z = e;
        for (std::size_t b = 0; b < c.nb; ++b) {
            z.hg[c.nb + b] = z.hh[c.nb + b] = z.hu[c.nb + b] = z.hL[c.nb + b] = 0.0;
            z.hc[c.nb + b] = 0;
        }
        const auto oz = run(c, z);
        EXPECT_EQ(oz.T, o.T) << ci;
        EXPECT_EQ(oz.lp, o.lp) << ci;
    }
}

// MITER_EXP_BRD=catpool: the leaf x category test on the degrees of freedom the EB shrinkage
// spends (exp_cat::AnovaIn::pool_df), against notes/catpool/cat_pool_ref.py: the same prototype
// functions with the three catpool edits applied to their source. Cases: kCases plus three with
// rare cells (1-3 rows per cell, regenerated from a second splitmix64 stream, seed + 1000).
const CaseDef kRare[] = {
    {21, 4, 16, 0.0, 1.0, 1.5, 1.0, 0.0, 1, 0.3},
    {22, 8, 12, 1.0, 1.0, 2.0, 1.5, 0.0, 1, 0.4},
    {23, 2, 20, 0.0, 1.0, 0.0, 2.0, 2.5, 1, 0.2},
};

Data make_rare(const CaseDef& c) {
    Data d = make(c);
    Rng r{c.seed + 1000U};
    const double lconst = (c.R > 0.0) ? 0.25 : 1.0;
    const std::size_t nl = c.nl;
    const std::size_t nb = c.nb;
    for (std::size_t i = 0; i < nl * nb; ++i) {
        if (d.hc[i] > 0) {
            const int cnt = 1 + static_cast<int>(r.unif() * 3.0);
            const double f = static_cast<double>(cnt) / static_cast<double>(d.hc[i]);
            d.hg[i] *= f;
            d.hh[i] *= f;
            d.hc[i] = cnt;
        }
    }
    for (std::size_t l = 0; l < nl; ++l) {
        d.lg[l] = d.lh[l] = d.lu[l] = d.lL[l] = 0.0;
        d.lc[l] = 0;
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

// python3 notes/catpool/cat_pool_ref.py
const Expect kPoolExpect[] = {
    // case 0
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
    // case 1
    {false, true, -0.46712740872407532, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 2
    {false,
     false,
     -2.5672778513236771,
     {0, 1, 1, 1, 1, 0, 0, 1},
     3.2746418840479334,
     3.6580030644353658,
     4,
     15.347723386519361,
     11.182703909946202,
     16.501396316870789,
     14.119584440181386},
    // case 3
    {false,
     false,
     -4.7022005612957027,
     {1, 1, 1, 0, 1, 1, 0},
     3.2747488389958108,
     1.9075742229472634,
     4,
     16.29473411548058,
     12.118327161654078,
     24.174601119374824,
     0.18671747291069363},
    // case 4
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
    // case 5
    {false, true, 0, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 6
    {false,
     false,
     -0.82883028857907426,
     {1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0},
     0.27950345003047183,
     5.0548078274228541,
     8,
     46.97708914664306,
     40.940378287103357,
     16.995268090309978,
     10.549387402655395},
    // rare case 0: seed 21
    {false,
     false,
     -2.9880934586122421,
     {0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0},
     5.5521387479022728,
     4.8689442460522132,
     4,
     20.598709048836927,
     15.33033771639391,
     25.249289218099982,
     21.066093827484092},
    // rare case 1: seed 22
    {false,
     false,
     -3.0335281938057741,
     {0, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0},
     3.0575888553400268,
     8.5409470071388505,
     8,
     4.2554907289983728,
     3.6493211330867541,
     20.857086954049187,
     16.273202840541192},
    // rare case 2: seed 23
    {false,
     false,
     -5.7226631018760141,
     {1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1},
     6.5139679023059056,
     1.600204113734371,
     2,
     16.956081081081081,
     8.4351464435146433,
     17.655946523512576,
     15.14252497458606},
};

void check(const miter::exp_cat::AnovaOut& o, const Expect& e, std::size_t ci) {
    ASSERT_EQ(o.none, e.none) << ci;
    ASSERT_EQ(o.gated, e.gated) << ci;
    expect_near(o.lp, e.lp, "lp", ci);
    if (e.gated) {
        return;
    }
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

miter::exp_cat::AnovaOut run_pool(const CaseDef& c, const Data& d, bool pool) {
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
    in.use_svd = true;
    in.kappa4 = c.k4;
    in.lim = 32;
    in.pool_df = pool;
    return miter::exp_cat::cat_anova(in);
}

TEST(ExpCat, PoolDfMatchesReference) {
    constexpr std::size_t n_main = sizeof(kCases) / sizeof(kCases[0]);
    constexpr std::size_t n_rare = sizeof(kRare) / sizeof(kRare[0]);
    static_assert(sizeof(kPoolExpect) / sizeof(kPoolExpect[0]) == n_main + n_rare);
    for (std::size_t ci = 0; ci < n_main; ++ci) {
        check(run_pool(kCases[ci], make(kCases[ci]), true), kPoolExpect[ci], ci);
    }
    for (std::size_t k = 0; k < n_rare; ++k) {
        check(run_pool(kRare[k], make_rare(kRare[k]), true), kPoolExpect[n_main + k], n_main + k);
    }
}

TEST(ExpCat, PoolDfChangesOnlyTheLeafCategoryTest) {
    // One leaf: no leaf x category test, catpool is the identity. Several leaves with rare
    // cells: the joint test's statistic no longer counts the shrunk-away main effect twice, so
    // its ln p is not smaller than without catpool on these cases.
    for (const CaseDef& c : {kCases[0], kCases[1]}) {
        const Data d = make(c);
        const auto a = run_pool(c, d, false);
        const auto b = run_pool(c, d, true);
        EXPECT_EQ(a.lp, b.lp);
        EXPECT_EQ(a.T, b.T);
        EXPECT_EQ(a.gated, b.gated);
    }
    int differ = 0;
    const auto cmp = [&differ](const CaseDef& c, const Data& d) {
        const auto a = run_pool(c, d, false);
        const auto b = run_pool(c, d, true);
        differ += (a.lp != b.lp) ? 1 : 0;
        EXPECT_GE(b.lp, a.lp - 1e-12) << c.seed;
    };
    for (const std::size_t ci : {2U, 3U, 4U, 6U}) {
        cmp(kCases[ci], make(kCases[ci]));
    }
    for (const CaseDef& c : kRare) {
        cmp(c, make_rare(c));
    }
    EXPECT_GE(differ, 3);
}

// MITER_EXP_BRD=catbin: the score form of the test (statistics and EB moments G^2 / H on the raw
// hessian) on catpool's degrees of freedom, referred to the scaled chi-square with the given
// kappa4 (sign kept) and cell sizes in rows. Reference: notes/catbin/cat_bin_ref.py (the
// prototype's catpool-patched eval_cat_v21 at use_secant_dl=False with the Pitman-Box edits), on
// every case at its own kappa4, at -1.3 and at +4.
const Expect kBinExpect[] = {
    // ---- kappa4 = own ----
    // case 0
    {false,
     false,
     -1.8286765520256181,
     {0, 0, 1, 1, 0, 1},
     0.77419785932510088,
     1.3293603402577518,
     1,
     6.2673235610753597,
     0,
     4.4890824961747393,
     4.4890824961747393},
    // case 1
    {false, true, -0.58220427551453857, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 2
    {false,
     false,
     -4.895148766206411,
     {0, 1, 1, 1, 1, 0, 0, 1},
     5.7026327080097321,
     3.6580030644353658,
     4,
     15.347723386519357,
     11.182703909946198,
     16.501396316870796,
     14.119584440181391},
    // case 3
    {false,
     false,
     -6.5909595613084857,
     {0, 0, 0, 1, 0, 0, 1},
     3.8979575721370781,
     1.9075742229472634,
     4,
     16.29473411548058,
     12.118327161654078,
     24.174601119374813,
     0.1867174729106936},
    // case 4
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
    // case 5
    {false, true, 0, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 6
    {false,
     false,
     -1.3716167865425275,
     {0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1},
     1.4036959732386181,
     5.0548078274228532,
     8,
     48.147735877570099,
     41.993721700013651,
     17.682222899762593,
     9.9146055387588081},
    // rare case 0: seed 21
    {false,
     false,
     -2.9880934586122421,
     {0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0},
     5.5521387479022728,
     4.8689442460522132,
     4,
     20.598709048836927,
     15.33033771639391,
     25.249289218099982,
     21.066093827484092},
    // rare case 1: seed 22
    {false,
     false,
     -6.2787032009931742,
     {1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1},
     7.4828729115196637,
     8.5409470071388505,
     8,
     4.2554907289983728,
     3.6493211330867541,
     20.857086954049194,
     16.273202840541192},
    // rare case 2: seed 23
    {false,
     false,
     -5.7226631018760141,
     {1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1},
     6.5139679023059056,
     1.600204113734371,
     2,
     16.956081081081081,
     8.4351464435146433,
     17.655946523512576,
     15.14252497458606},
    // ---- kappa4 = -1.3 ----
    // case 0
    {false,
     false,
     -1.8431327532251585,
     {0, 0, 1, 1, 0, 1},
     0.77419785932510088,
     1.3293603402577518,
     1,
     6.2673235610753597,
     0,
     4.4890824961747393,
     4.4890824961747393},
    // case 1
    {false, true, -0.57082245226268113, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 2
    {false,
     false,
     -5.1202861154835162,
     {0, 1, 1, 1, 1, 0, 0, 1},
     5.7026327080097321,
     3.6580030644353658,
     4,
     15.347723386519357,
     11.182703909946198,
     16.501396316870796,
     14.119584440181391},
    // case 3
    {false,
     false,
     -6.9625838720312991,
     {0, 0, 0, 1, 0, 0, 1},
     3.8979575721370781,
     1.9075742229472634,
     4,
     16.29473411548058,
     12.118327161654078,
     24.174601119374813,
     0.1867174729106936},
    // case 4
    {false,
     false,
     -11.581963686500236,
     {0, 0, 0, 0, 1, 0, 0, 1, 1},
     25.451441437390891,
     2.6549281339058517,
     2,
     45.395737200615251,
     21.621948150012589,
     30.26532407284251,
     30.070365458112331},
    // case 5
    {false, true, 0, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 6
    {false,
     false,
     -1.4179354442185046,
     {0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1},
     1.4036959732386181,
     5.0548078274228532,
     8,
     48.147735877570099,
     41.993721700013651,
     17.682222899762593,
     9.9146055387588081},
    // rare case 0: seed 21
    {false,
     false,
     -3.285867084386723,
     {0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0},
     5.5521387479022728,
     4.8689442460522132,
     4,
     20.598709048836927,
     15.33033771639391,
     25.249289218099982,
     21.066093827484092},
    // rare case 1: seed 22
    {false,
     false,
     -6.7762295388297078,
     {1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1},
     7.4828729115196637,
     8.5409470071388505,
     8,
     4.2554907289983728,
     3.6493211330867541,
     20.857086954049194,
     16.273202840541192},
    // rare case 2: seed 23
    {false,
     false,
     -12.582282769340441,
     {1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1},
     6.5139679023059056,
     1.600204113734371,
     2,
     16.956081081081081,
     8.4351464435146433,
     17.655946523512576,
     15.14252497458606},
    // ---- kappa4 = 4.0 ----
    // case 0
    {false,
     false,
     -1.7894992400671841,
     {0, 0, 1, 1, 0, 1},
     0.77419785932510088,
     1.3293603402577518,
     1,
     6.2673235610753597,
     0,
     4.4890824961747393,
     4.4890824961747393},
    // case 1
    {false, true, -0.61447886849349598, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 2
    {false,
     false,
     -4.711449698560136,
     {0, 1, 1, 1, 1, 0, 0, 1},
     5.7026327080097321,
     3.6580030644353658,
     4,
     15.347723386519357,
     11.182703909946198,
     16.501396316870796,
     14.119584440181391},
    // case 3
    {false,
     false,
     -5.697186091549538,
     {0, 0, 0, 1, 0, 0, 1},
     3.8979575721370781,
     1.9075742229472634,
     4,
     16.29473411548058,
     12.118327161654078,
     24.174601119374813,
     0.1867174729106936},
    // case 4
    {false,
     false,
     -10.507142505691464,
     {0, 0, 0, 0, 1, 0, 0, 1, 1},
     25.451441437390891,
     2.6549281339058517,
     2,
     45.395737200615251,
     21.621948150012589,
     30.26532407284251,
     30.070365458112331},
    // case 5
    {false, true, 0, {}, 0, 0, 0, 0, 0, 0, 0},
    // case 6
    {false,
     false,
     -1.3013650929262748,
     {0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1},
     1.4036959732386181,
     5.0548078274228532,
     8,
     48.147735877570099,
     41.993721700013651,
     17.682222899762593,
     9.9146055387588081},
    // rare case 0: seed 21
    {false,
     false,
     -2.4038675777688949,
     {0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0},
     5.5521387479022728,
     4.8689442460522132,
     4,
     20.598709048836927,
     15.33033771639391,
     25.249289218099982,
     21.066093827484092},
    // rare case 1: seed 22
    {false,
     false,
     -5.190255906829691,
     {1, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1},
     7.4828729115196637,
     8.5409470071388505,
     8,
     4.2554907289983728,
     3.6493211330867541,
     20.857086954049194,
     16.273202840541192},
    // rare case 2: seed 23
    {false,
     false,
     -4.8530213800928967,
     {1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1},
     6.5139679023059056,
     1.600204113734371,
     2,
     16.956081081081081,
     8.4351464435146433,
     17.655946523512576,
     15.14252497458606},
};

miter::exp_cat::AnovaOut run_bin(const CaseDef& c, const Data& d, double k4, bool score) {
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
    in.use_svd = true;
    in.kappa4 = k4;
    in.lim = 32;
    in.pool_df = true;
    in.score = score;
    return miter::exp_cat::cat_anova(in);
}

TEST(ExpCat, ScoreMatchesReference) {
    constexpr std::size_t n_main = sizeof(kCases) / sizeof(kCases[0]);
    constexpr std::size_t n_rare = sizeof(kRare) / sizeof(kRare[0]);
    constexpr std::size_t n_all = n_main + n_rare;
    static_assert(sizeof(kBinExpect) / sizeof(kBinExpect[0]) == 3U * n_all);
    for (std::size_t r = 0; r < 3U; ++r) {
        for (std::size_t ci = 0; ci < n_all; ++ci) {
            const CaseDef& c = (ci < n_main) ? kCases[ci] : kRare[ci - n_main];
            const Data d = (ci < n_main) ? make(c) : make_rare(c);
            const double k4 = (r == 0U) ? c.k4 : ((r == 1U) ? -1.3 : 4.0);
            check(run_bin(c, d, k4, true), kBinExpect[r * n_all + ci], r * n_all + ci);
        }
    }
}

TEST(ExpCat, ScoreIsCatpoolForSquaredLoss) {
    // Squared loss, unit hessians (cell size in rows = h^2 / u), kappa4 >= 0: catbin is catpool
    // with pbox, bit for bit.
    int n = 0;
    for (const CaseDef& c : {kCases[4], kCases[5], kRare[0], kRare[2]}) {
        ASSERT_EQ(c.R, 0.0);
        const Data d = (c.seed >= 21U) ? make_rare(c) : make(c);
        for (const double k4 : {0.0, c.k4, 4.0}) {
            const auto a = run_bin(c, d, k4, false);
            const auto b = run_bin(c, d, k4, true);
            EXPECT_EQ(a.lp, b.lp) << c.seed << " " << k4;
            EXPECT_EQ(a.T, b.T) << c.seed;
            EXPECT_EQ(a.gated, b.gated) << c.seed;
            EXPECT_EQ(a.tau_a2, b.tau_a2) << c.seed;
            EXPECT_EQ(a.tau_g2, b.tau_g2) << c.seed;
            EXPECT_EQ(a.left, b.left) << c.seed;
            ++n;
        }
    }
    EXPECT_EQ(n, 12);
}

TEST(ExpCat, SignedKurtosisOfBernoulliResiduals) {
    // One leaf of balanced 0/1 labels at p = 1/2 (g = p - y, h = p (1 - p)): every z^2 = 1, so the
    // excess kurtosis is exactly -2; pbox's floored version reads 0. Rare labels (p = 0.1, 2 of 20
    // rows): the Bernoulli value 1 / (p (1 - p)) - 6 = 5.11..., both agree.
    miter::exp_brd::KsLeaf lv{};
    const auto add_row = [&lv](double g, double h, double mu) {
        const double r = g - h * mu;
        lv.cnt += 1.0;
        lv.H += h;
        lv.H2 += h * h;
        lv.S += r * r;
        lv.A2 += r * r / h;
        lv.A4 += (r * r) * (r * r) / (h * h);
    };
    for (int i = 0; i < 10; ++i) {
        add_row(0.5 - static_cast<double>(i % 2), 0.25, 0.0);
    }
    const double v = 1.0;
    EXPECT_NEAR(miter::exp_brd::pooled_kurtosis_signed(1U, &lv, &v, 1e-18), -2.0, 1e-12);
    EXPECT_EQ(miter::exp_brd::pooled_kurtosis(1U, &lv, &v, 1e-18), 0.0);
    miter::exp_brd::KsLeaf rare{};
    lv = rare;
    for (int i = 0; i < 20; ++i) {
        add_row(0.1 - ((i < 2) ? 1.0 : 0.0), 0.09, 0.0);
    }
    const double k = miter::exp_brd::pooled_kurtosis_signed(1U, &lv, &v, 1e-18);
    EXPECT_NEAR(k, 1.0 / 0.09 - 6.0, 1e-9);
    EXPECT_EQ(miter::exp_brd::pooled_kurtosis(1U, &lv, &v, 1e-18), k);
}

} // namespace
