// MITER_EXP_BRD=paircat: parity of the (num, cat) and (cat, cat) parts of the within-leaf 2-way
// screen (exp_paircat.hpp, after exp_pair's (num, num) part) with the prototype's
// walsh_pair_screen (notes/gemini_brd_v2/sim_brd_v2.py). Reference values:
// notes/miter_v2/portcat/paircat_ref.py on the same splitmix64 inputs.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "core/exp_pair.hpp"
#include "core/exp_paircat.hpp"

namespace {

constexpr std::size_t kN = 400U;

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

enum class Kind { NumCat, CatCat, Mixed, Noise };

struct CaseDef {
    std::uint64_t seed;
    std::size_t p;
    std::vector<std::uint32_t> cnb;
    Kind kind;
};

struct Expect {
    bool is_cat;
    std::uint32_t feature;
    int bin;
    std::vector<int> mask;
    double u;
};

struct Out {
    bool is_cat = false;
    std::uint32_t feature = 0U;
    int bin = 0;
    std::vector<std::uint8_t> mask;
    double u = -1.0;
};

Out run(const CaseDef& c) {
    Rng r{c.seed};
    const std::size_t p = c.p;
    const std::size_t k = c.cnb.size();
    constexpr std::uint32_t nbn = 10U;
    std::vector<std::uint8_t> bins((p + k) * kN);
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < kN; ++i) {
            bins[j * kN + i] = static_cast<std::uint8_t>(static_cast<int>(r.unif() * nbn));
        }
    }
    for (std::size_t q = 0; q < k; ++q) {
        for (std::size_t i = 0; i < kN; ++i) {
            bins[(p + q) * kN + i] =
                static_cast<std::uint8_t>(static_cast<int>(r.unif() * c.cnb[q]));
        }
    }
    std::vector<float> g(kN);
    std::vector<float> u(kN);
    std::vector<miter::LeafId> leaf(kN);
    std::int32_t leaf_c[2] = {0, 0};
    for (std::size_t i = 0; i < kN; ++i) {
        const double noise = 2.0 * r.unif() - 1.0;
        double s = 0.0;
        const auto num = [&](std::size_t j) { return bins[j * kN + i]; };
        const auto cat = [&](std::size_t q) { return bins[(p + q) * kN + i]; };
        if (c.kind == Kind::NumCat) {
            const int cc = cat(0);
            s = (num(0) > 4 ? 1.0 : -1.0) * ((cc == 0 || cc == 2 || cc == 3) ? 1.0 : -1.0);
        } else if (c.kind == Kind::CatCat) {
            s = ((cat(0) % 2) == (cat(1) % 2)) ? 1.0 : -1.0;
        } else if (c.kind == Kind::Mixed) {
            s = 0.4 * (num(1) > 4 ? 1.0 : -1.0) * (cat(1) < 3 ? 1.0 : -1.0);
        }
        g[i] = static_cast<float>(0.6 * s + noise);
        u[i] = static_cast<float>(0.2 + 0.05 * r.unif());
        leaf[i] = (r.unif() < 0.5) ? 1U : 0U;
        ++leaf_c[leaf[i]];
    }
    miter::exp_pair::Columns cols;
    for (std::size_t j = 0; j < p; ++j) {
        std::vector<std::uint32_t> counts(nbn, 0U);
        for (std::size_t i = 0; i < kN; ++i) {
            ++counts[bins[j * kN + i]];
        }
        cols.feature.push_back(static_cast<std::uint32_t>(j));
        cols.med.push_back(miter::exp_pair::median_bin(counts, kN, nbn));
        cols.nan_bin.push_back(255U);
    }
    miter::exp_paircat::CatCols cats;
    for (std::size_t q = 0; q < k; ++q) {
        cats.feature.push_back(static_cast<std::uint32_t>(p + q));
        cats.nb.push_back(c.cnb[q]);
        cats.n_cats.push_back(c.cnb[q]);
    }
    const double phi[2] = {1.0, 1.2};
    const std::int32_t min_c = 5;
    Out o;
    double best = -1.0;
    if (p >= 2U) {
        const auto sd =
            miter::exp_pair::screen(cols, bins.data(), kN, nullptr, true, kN, leaf.data(), 2U,
                                    g.data(), u.data(), phi, leaf_c, min_c);
        best = sd.u;
        o.feature = sd.feature;
        o.bin = sd.bin;
        o.u = sd.u;
    }
    const auto pc =
        miter::exp_paircat::screen(cols, cats, bins.data(), kN, nullptr, true, kN, leaf.data(), 2U,
                                   g.data(), u.data(), phi, leaf_c, min_c, best);
    if (pc.u > best) {
        o.is_cat = pc.is_cat;
        o.feature = pc.feature;
        o.bin = pc.bin;
        o.mask = pc.mask;
        o.u = pc.u;
    }
    return o;
}

TEST(ExpPairCat, MatchesPrototype) {
    const CaseDef cases[] = {
        {21, 1, {6}, Kind::NumCat},
        {22, 0, {5, 4, 6}, Kind::CatCat},
        {23, 3, {5, 7}, Kind::Mixed},
        {24, 2, {3, 4}, Kind::Noise},
    };
    // python3 notes/miter_v2/portcat/paircat_ref.py
    const Expect expect[] = {
        {false, 0, 4, {}, 102.97748510336693},
        {true, 0, 0, {1, 0, 1, 0, 1}, 75.249152899989213},
        {false, 1, 4, {}, 25.688683116385437},
        {true, 0, 0, {1, 0, 1}, 2.3436110409171302},
    };
    for (std::size_t ci = 0; ci < 4U; ++ci) {
        const Out o = run(cases[ci]);
        const Expect& e = expect[ci];
        EXPECT_NEAR(o.u, e.u, 1e-9 * std::max(1.0, e.u)) << ci;
        ASSERT_EQ(o.is_cat, e.is_cat) << ci;
        // The prototype numbers categorical columns from 0; here they follow the p numeric ones.
        const std::uint32_t want_f =
            e.is_cat ? static_cast<std::uint32_t>(cases[ci].p) + e.feature : e.feature;
        EXPECT_EQ(o.feature, want_f) << ci;
        if (e.is_cat) {
            ASSERT_EQ(o.mask.size(), e.mask.size()) << ci;
            for (std::size_t b = 0; b < e.mask.size(); ++b) {
                EXPECT_EQ(static_cast<int>(o.mask[b]), e.mask[b]) << ci << " bin " << b;
            }
        } else {
            EXPECT_EQ(o.bin, e.bin) << ci;
        }
    }
}

TEST(ExpPairCat, PairCountsAllKinds) {
    // 3 numeric x 2 categorical (3..32) + C(2, 2) categorical pairs (<= 16 categories).
    miter::exp_pair::Columns cols;
    cols.feature = {0, 1, 2};
    cols.med = {1, 1, 1};
    cols.nan_bin = {255, 255, 255};
    miter::exp_paircat::CatCols cats;
    cats.feature = {3, 4, 5};
    cats.nb = {5, 40, 4};
    cats.n_cats = {5, 40, 2}; // 40 categories: no pairs; a binary column: none either
    std::vector<std::uint8_t> bins(6U * 8U, 0U);
    std::vector<float> g(8U, 0.0F);
    std::vector<miter::LeafId> leaf(8U, 0U);
    const double phi = 1.0;
    const std::int32_t lc = 8;
    const auto r =
        miter::exp_paircat::screen(cols, cats, bins.data(), 8U, nullptr, true, 8U, leaf.data(), 1U,
                                   g.data(), g.data(), &phi, &lc, 1, -1.0);
    EXPECT_EQ(r.n_pairs, 3U); // 3 x 1 + 0
}

} // namespace
