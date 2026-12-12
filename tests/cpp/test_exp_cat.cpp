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

// MITER_EXP_BRD=catcomb: the main and the joint test combined by the exact null of their minimum
// p-value under the nested model T = X + Y (exp_cat::combine_lp). Reference: notes/catcomb/comb.py
// and notes/catcomb/cat_comb_ref.py (same steps in numpy; the ANOVA cases through the prototype's
// eval_cat_v21 with the catpool / catbin patches and the combination swapped in).
struct CombCase {
    double df_a, va, qa, df_t, vt, qt, lp;
};

const CombCase kComb[] = {
    {2, 1, 2.4079456086518718, 10, 1, 8.29547176094108, -0.79659514822277311},
    {2, 1, 27.631021115928547, 10, 1, 29.588298445074422, -13.14121993098693},
    {2, 0.80000000000000004, 5.9207265084744041, 10, 0.90000000000000002, 13.286709586281225,
     -2.6414844122056622},
    {2, 1.6000000000000001, 2.2681332182168386, 10, 1.1000000000000001, 8.1864104262098518,
     -0.82053011800084363},
    {2, 1.6000000000000001, 39.937605859055139, 10, 1.1000000000000001, 30.837766157634498,
     -13.455742083327483},
    {23, 1, 36.131062571633066, 60, 1, 68.972068739171078, -2.7070613224224487},
    {23, 0.80000000000000004, 25.754970253289343, 60, 0.90000000000000002, 56.821940403738026,
     -0.84645757193085813},
    {23, 0.80000000000000004, 64.025870498341746, 60, 0.90000000000000002, 97.292914248449662,
     -13.133347212376286},
    {23, 1.6000000000000001, 39.977389178671508, 60, 1.1000000000000001, 69.394512633552139,
     -2.8132955493822989},
    {1, 1, 1.074194170857586, 3, 1, 1.869168403388715, -0.83856146605030557},
    {1, 1, 23.928126976934827, 3, 1, 16.266236196238129, -13.196945520172903},
    {1, 0.80000000000000004, 3.8635758433165073, 3, 0.90000000000000002, 4.5873952385502959,
     -2.6932679072053487},
    {1, 1.6000000000000001, 0.87705249249025108, 3, 1.1000000000000001, 1.7965441777662663,
     -0.85584792070794169},
    {1, 1.6000000000000001, 35.374749688184863, 3, 1.1000000000000001, 17.191937829231641,
     -13.815510557964272},
    {7, 1, 14.703046671875491, 7.5, 1, 10.418712096953826, -3.0747886932160302},
    {7, 0.80000000000000004, 8.299324179757452, 7.5, 0.90000000000000002, 6.0602471929220565,
     -1.0781815871064389},
    {7, 0.80000000000000004, 35.431393060750196, 7.5, 0.90000000000000002, 24.042409885400001,
     -13.230973095561788},
    {7, 1.6000000000000001, 17.026771886119175, 7.5, 1.1000000000000001, 10.536176676095199,
     -2.5257286443082552},
    {5, 1, 6.0644299841549056, 140, 1, 135.14904332692618, -0.722447940902464},
    {5, 1, 35.888186879672872, 140, 1, 197.45076968960871, -13.122606187351487},
    {5, 0.80000000000000004, 10.862518286929424, 140, 0.90000000000000002, 153.15555722325658,
     -2.5743887009223805},
    {5, 1.6000000000000001, 6.1096020056504541, 140, 1.1000000000000001, 134.88165166053932,
     -0.73337614375273397},
    {5, 1.6000000000000001, 49.628757548976864, 140, 1.1000000000000001, 200.55045011099287,
     -13.124041644207296},
    {39, 1, 55.747696744280596, 251.80000000000001, 1, 270.46636349700674, -2.6201196829647184},
    {39, 0.80000000000000004, 42.725090328823946, 251.80000000000001, 0.90000000000000002,
     245.85257318460978, -0.77372352122560095},
    {39, 0.80000000000000004, 88.61369732754747, 251.80000000000001, 0.90000000000000002,
     322.74740731716577, -13.123327797527955},
    {39, 1.6000000000000001, 60.575048212377851, 251.80000000000001, 1.1000000000000001,
     271.3647719818785, -2.6542917806639981},
    {3, 1, 2.5, 30, 1, 80, -12.445321375838176},
    {3, 1, 600, 30, 1, 600, -296.332516824587},
    {10, 1, 40, 11, 1, 41, -10.685276457687962},
    {10, 1, 30, 8, 1, 25, -6.3693442036729593},
    {10, 2, 30, 12, 1, 35, -6.9732351271858359},
    {4, 0.29999999999999999, 12, 9, 0.5, 20, -7.9997840840386756},
};

TEST(ExpCat, CombineMatchesReference) {
    std::size_t ci = 0;
    for (const CombCase& c : kComb) {
        const double lp = miter::exp_cat::combine_lp(c.df_a, c.va, c.qa, c.df_t, c.vt, c.qt, true);
        expect_near(lp, c.lp, "lp", ci);
        // Between the plain minimum (the tests are the same test) and Bonferroni (disjoint).
        const double lp1 = miter::exp_a1::log_chi2_sf(c.df_a / c.va, c.qa / c.va);
        const double lp2 = miter::exp_a1::log_chi2_sf(c.df_t / c.vt, c.qt / c.vt);
        const double lm = std::min(lp1, lp2);
        EXPECT_GE(lp, std::min(0.0, lm) - 1e-12) << ci;
        EXPECT_LE(lp, std::min(0.0, lm + miter::exp_cat::kLn2) + 1e-12) << ci;
        EXPECT_EQ(miter::exp_cat::combine_lp(c.df_a, c.va, c.qa, c.df_t, c.vt, c.qt, false),
                  std::min(0.0, lm + miter::exp_cat::kLn2))
            << ci;
        ++ci;
    }
}

TEST(ExpCat, CombineIsTheExactNullOfTheMinimum) {
    // Monte Carlo is in notes/catcomb; here the closed cases. a >= b (the main test's critical
    // value is past the joint one's): the main test's rejection implies the joint one's, so r = 1
    // and the combined p is the minimum itself. df_y <= 0 / vy <= 0: no nesting, Bonferroni.
    const double lm = miter::exp_a1::log_chi2_sf(10.0 / 1.5, 60.0 / 1.5);
    EXPECT_LT(lm, miter::exp_a1::log_chi2_sf(20.0 / 0.8, 50.0 / 0.8));
    EXPECT_EQ(miter::exp_cat::combine_lp(10.0, 1.5, 60.0, 20.0, 0.8, 50.0, true), lm);
    EXPECT_EQ(miter::exp_cat::combine_lp(10.0, 1.0, 30.0, 8.0, 1.0, 25.0, true),
              miter::exp_cat::combine_lp(10.0, 1.0, 30.0, 8.0, 1.0, 25.0, false));
    EXPECT_EQ(miter::exp_cat::combine_lp(10.0, 2.0, 30.0, 12.0, 1.0, 35.0, true),
              miter::exp_cat::combine_lp(10.0, 2.0, 30.0, 12.0, 1.0, 35.0, false));
    // The inverse chi-square: ln sf at the returned value is the target.
    for (const double k : {0.4, 1.0, 2.0, 7.3, 60.0, 400.0}) {
        for (const double lp : {-0.01, -0.7, -3.0, -40.0, -600.0}) {
            const double c = miter::exp_cat::chi2_isf_log(k, lp);
            EXPECT_NEAR(miter::exp_a1::log_chi2_sf(k, c), lp, 1e-9 * std::max(1.0, -lp)) << k;
        }
    }
}

const double kCombBinLp[] = {
    -1.8286765520256181, -0.58220427551453857, -4.9798021126319272, -6.6401227107901821,
    -11.241757248654954, -0.10934177191301017, -1.5531602510097116, -3.1564681943933177,
    -6.3245405367639602, -5.8408213490077241,  -1.8431327532251585, -0.57082245226268113,
    -5.2087197857072152, -7.0159350982669384,  -11.709906496103605, -0.10402984080081087,
    -1.5998067816119284, -3.5319005638588061,  -6.8805918628287834, -12.79978470313972,
    -1.7894992400671841, -0.61447886849349598, -4.7816130026100199, -5.7401279379537939,
    -10.573475718834359, -0.12453958780831553, -1.4783893689163448, -2.5321740056611279,
    -5.2152578177300581, -4.9788298001747187,
};

const double kCombPoolLp[] = {
    -11.399223692613365,
    -0.10934177191301017,
    -3.1564681943933177,
    -8.8002134229279942,
};

TEST(ExpCat, CombAnovaMatchesReference) {
    constexpr std::size_t n_main = sizeof(kCases) / sizeof(kCases[0]);
    constexpr std::size_t n_rare = sizeof(kRare) / sizeof(kRare[0]);
    constexpr std::size_t n_all = n_main + n_rare;
    static_assert(sizeof(kCombBinLp) / sizeof(kCombBinLp[0]) == 3U * n_all);
    const auto with = [](miter::exp_cat::AnovaIn in, bool comb) {
        in.comb = comb;
        return miter::exp_cat::cat_anova(in);
    };
    const auto input = [](const CaseDef& c, const Data& d, double k4, bool score) {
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
        return in;
    };
    // catcomb changes the lp only: the partition, its statistics and the gate are the same.
    const auto same_rest = [](const miter::exp_cat::AnovaOut& a, const miter::exp_cat::AnovaOut& b,
                              std::size_t ci) {
        EXPECT_EQ(a.gated, b.gated) << ci;
        EXPECT_EQ(a.none, b.none) << ci;
        EXPECT_EQ(a.T, b.T) << ci;
        EXPECT_EQ(a.left, b.left) << ci;
        EXPECT_EQ(a.tau_a2, b.tau_a2) << ci;
        EXPECT_EQ(a.tau_g2, b.tau_g2) << ci;
        EXPECT_LE(b.lp, a.lp + 1e-12) << ci; // never more conservative than Bonferroni
    };
    for (std::size_t r = 0; r < 3U; ++r) {
        for (std::size_t ci = 0; ci < n_all; ++ci) {
            const CaseDef& c = (ci < n_main) ? kCases[ci] : kRare[ci - n_main];
            const Data d = (ci < n_main) ? make(c) : make_rare(c);
            const double k4 = (r == 0U) ? c.k4 : ((r == 1U) ? -1.3 : 4.0);
            const auto in = input(c, d, k4, true);
            const auto off = with(in, false);
            const auto on = with(in, true);
            expect_near(on.lp, kCombBinLp[r * n_all + ci], "lp", r * n_all + ci);
            same_rest(off, on, r * n_all + ci);
        }
    }
    std::size_t k = 0;
    for (const CaseDef& c : {kCases[4], kCases[5], kRare[0], kRare[2]}) {
        const Data d = (c.seed >= 21U) ? make_rare(c) : make(c);
        const auto in = input(c, d, 0.0, false);
        const auto off = with(in, false);
        const auto on = with(in, true);
        expect_near(on.lp, kCombPoolLp[k], "lp pool", k);
        same_rest(off, on, k);
        ++k;
    }
}

} // namespace
