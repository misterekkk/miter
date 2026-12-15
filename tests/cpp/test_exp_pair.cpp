// MITER_EXP_BRD=pair (research switch, off by default): parity of the within-leaf 2-way screen with
// the prototype's walsh_pair_screen (notes/gemini_brd_v2/sim_brd_v2.py, numeric part). Reference
// values: notes/miter_v2/port3/pair_ref.py on the same deterministic inputs.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "core/exp_pair.hpp"

namespace {

using miter::exp_pair::Columns;

struct Case {
    std::vector<std::uint8_t> bins; // column-major, n per column
    std::vector<float> g;
    std::vector<float> u;
    std::vector<miter::LeafId> leaf;
    Columns cols;
};

Case make_case(int which) {
    constexpr std::size_t n = 240U;
    constexpr std::size_t p = 5U;
    constexpr std::uint32_t nb = 10U;
    Case c;
    c.bins.resize(n * p);
    for (std::size_t j = 0; j < p; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            c.bins[j * n + i] =
                static_cast<std::uint8_t>((i * (7U + 2U * j) + 13U * j + (i / 17U)) % nb);
        }
    }
    const double amp = (which == 0) ? 0.6 : 0.05;
    for (std::size_t i = 0; i < n; ++i) {
        const double s0 = (c.bins[0 * n + i] > 4U) ? 1.0 : -1.0;
        const double s2 = (c.bins[2 * n + i] > 4U) ? 1.0 : -1.0;
        c.g.push_back(
            static_cast<float>(amp * s0 * s2 + 0.3 * std::sin(static_cast<double>(i) * 0.37)));
        c.u.push_back(static_cast<float>(0.25 + 0.01 * static_cast<double>(i % 5U)));
        c.leaf.push_back(static_cast<miter::LeafId>(i % 2U));
    }
    for (std::size_t j = 0; j < p; ++j) {
        std::vector<std::uint32_t> counts(nb, 0U);
        for (std::size_t i = 0; i < n; ++i) {
            ++counts[c.bins[j * n + i]];
        }
        c.cols.feature.push_back(static_cast<std::uint32_t>(j));
        c.cols.med.push_back(miter::exp_pair::median_bin(counts, n, nb));
        c.cols.nan_bin.push_back(static_cast<std::uint8_t>(nb));
    }
    return c;
}

miter::exp_pair::Seed run(const Case& c) {
    const double phi[2] = {1.0, 1.3};
    const std::int32_t leaf_c[2] = {120, 120};
    return miter::exp_pair::screen(c.cols, c.bins.data(), c.g.size(), nullptr, true, c.g.size(),
                                   c.leaf.data(), 2U, c.g.data(), c.u.data(), phi, leaf_c, 5);
}

} // namespace

TEST(ExpPair, MedianBinsMatchPrototype) {
    const Case c = make_case(0);
    const std::vector<std::uint8_t> want = {4, 5, 5, 5, 4};
    EXPECT_EQ(c.cols.med, want);
}

TEST(ExpPair, SeedMatchesPrototype) {
    const auto s = run(make_case(0));
    EXPECT_TRUE(s.found);
    EXPECT_EQ(s.feature, 0U);
    EXPECT_EQ(s.bin, 4U);
    EXPECT_NEAR(s.u, 72.4178590885324, 1e-9 * 72.4);
    EXPECT_NEAR(s.bar, 2.92896825396854, 1e-12);
}

TEST(ExpPair, WeakPairStaysBelowTheBar) {
    const auto s = run(make_case(1));
    EXPECT_FALSE(s.found);
    EXPECT_NEAR(s.u, 0.690888028090777, 1e-9);
}

// MITER_EXP_BRD=pairall (notes/v3clean): the screen's column selection beyond the work budget.
// Reference: notes/v3clean/pair_sel_ref.py (numpy + scipy) on the same deterministic inputs.
namespace {

struct WideCase {
    std::size_t n = 2400U;
    std::size_t p = 600U;
    std::vector<std::uint8_t> bins;
    std::vector<float> g;
    std::vector<float> u;
    std::vector<miter::LeafId> leaf;
    Columns cols;
};

WideCase make_wide() {
    WideCase c;
    constexpr std::uint32_t nb = 10U;
    c.bins.resize(c.n * c.p);
    for (std::size_t j = 0; j < c.p; ++j) {
        for (std::size_t i = 0; i < c.n; ++i) {
            const std::uint64_t v = (static_cast<std::uint64_t>(i) * 2654435761ULL +
                                     static_cast<std::uint64_t>(j) * 97003ULL +
                                     static_cast<std::uint64_t>(i * j) * 31ULL) %
                                    1000003ULL;
            c.bins[j * c.n + i] = static_cast<std::uint8_t>(v % nb);
        }
    }
    const auto sgn = [&](std::size_t j, std::size_t i) {
        return c.bins[j * c.n + i] > 4U ? 1.0 : -1.0;
    };
    for (std::size_t i = 0; i < c.n; ++i) {
        c.g.push_back(static_cast<float>(0.12 * sgn(550, i) + 0.08 * sgn(3, i) +
                                         0.5 * std::sin(static_cast<double>(i) * 0.37)));
        c.u.push_back(static_cast<float>(0.25 + 0.01 * static_cast<double>(i % 5U)));
        c.leaf.push_back(static_cast<miter::LeafId>(i % 2U));
    }
    for (std::size_t j = 0; j < c.p; ++j) {
        std::vector<std::uint32_t> counts(nb, 0U);
        for (std::size_t i = 0; i < c.n; ++i) {
            ++counts[c.bins[j * c.n + i]];
        }
        c.cols.feature.push_back(static_cast<std::uint32_t>(j));
        c.cols.med.push_back(miter::exp_pair::median_bin(counts, c.n, nb));
        c.cols.nan_bin.push_back(static_cast<std::uint8_t>(nb));
    }
    return c;
}

// Straightforward per-column log p of the leaf-pooled main effect (independent of select_columns'
// loops).
std::vector<double> naive_lp(const WideCase& c, const double* phi) {
    std::vector<double> lp(c.p, 0.0);
    for (std::size_t j = 0; j < c.p; ++j) {
        double z = 0.0;
        double s = 0.0;
        for (std::size_t l = 0; l < 2U; ++l) {
            double gm = 0.0;
            double mm = 0.0;
            double cnt = 0.0;
            for (std::size_t i = l; i < c.n; i += 2U) {
                gm += c.g[i];
                mm += (c.bins[j * c.n + i] > c.cols.med[j]) ? 1.0 : -1.0;
                cnt += 1.0;
            }
            gm /= cnt;
            mm /= cnt;
            double cc = 0.0;
            double vm = 0.0;
            double vs = 0.0;
            for (std::size_t i = l; i < c.n; i += 2U) {
                const double m = ((c.bins[j * c.n + i] > c.cols.med[j]) ? 1.0 : -1.0) - mm;
                const double gl = c.g[i] - gm;
                cc += gl * m;
                vm += c.u[i] * m * m;
                vs += gl * gl * m * m;
            }
            const double v = std::max(phi[l] * vm, vs);
            if (v > 1e-18) {
                z += cc * cc / v;
                s += 1.0;
            }
        }
        lp[j] = (s > 0.0) ? miter::exp_a1::log_chi2_sf(s, z) : 0.0;
    }
    return lp;
}

} // namespace

TEST(ExpPair, PairAllMainEffectMatchesNumpy) {
    const WideCase c = make_wide();
    const double phi[2] = {1.0, 1.3};
    const auto lp = naive_lp(c, phi);
    EXPECT_NEAR(lp[3], -24.7185380641539, 1e-7);
    EXPECT_NEAR(lp[550], -56.156689132181, 1e-7);
    EXPECT_NEAR(lp[10], -0.158864607781875, 1e-9);
}

TEST(ExpPair, PairAllSelectsTheBestMainEffects) {
    const WideCase c = make_wide();
    const double phi[2] = {1.0, 1.3};
    const std::int32_t leaf_c[2] = {1200, 1200};
    std::size_t n_all = 0U;
    const Columns sel = miter::exp_pair::select_columns(c.cols, c.bins.data(), c.n, nullptr, true,
                                                        c.n, c.leaf.data(), 2U, c.g.data(),
                                                        c.u.data(), phi, leaf_c, 5, &n_all);
    EXPECT_EQ(n_all, 600U * 599U / 2U);
    // M = the most columns with 2400 M (M - 1) / 2 <= 2^25 (numpy: 167).
    ASSERT_EQ(sel.feature.size(), 167U);
    const auto lp = naive_lp(c, phi);
    std::vector<bool> in(c.p, false);
    for (std::size_t q = 0; q < sel.feature.size(); ++q) {
        if (q > 0U) {
            EXPECT_LT(sel.feature[q - 1U], sel.feature[q]); // column order kept
        }
        in[sel.feature[q]] = true;
        EXPECT_EQ(sel.med[q], c.cols.med[sel.feature[q]]);
    }
    EXPECT_TRUE(in[3]);
    EXPECT_TRUE(in[550]); // beyond the old first-64 cap
    double worst_in = -1e300;
    double best_out = 1e300;
    for (std::size_t j = 0; j < c.p; ++j) {
        if (in[j]) {
            worst_in = std::max(worst_in, lp[j]);
        } else {
            best_out = std::min(best_out, lp[j]);
        }
    }
    EXPECT_LE(worst_in, best_out); // numpy: -0.0829 vs -0.0819
    // The screen on the selection charges H(pairs screened), not H(all pairs).
    const auto seed =
        miter::exp_pair::screen(sel, c.bins.data(), c.n, nullptr, true, c.n, c.leaf.data(), 2U,
                                c.g.data(), c.u.data(), phi, leaf_c, 5);
    EXPECT_NEAR(seed.bar, miter::exp_brd::harmonic_H(167.0 * 166.0 / 2.0), 1e-12);
}

TEST(ExpPair, PairAllKeepsEveryColumnWithinTheBudget) {
    // 240 rows: M = 529 >= 5 columns, so the selection is every column, unchanged.
    const Case c = make_case(0);
    const double phi[2] = {1.0, 1.3};
    const std::int32_t leaf_c[2] = {120, 120};
    const Columns sel = miter::exp_pair::select_columns(c.cols, c.bins.data(), c.g.size(), nullptr,
                                                        true, c.g.size(), c.leaf.data(), 2U,
                                                        c.g.data(), c.u.data(), phi, leaf_c, 5);
    EXPECT_EQ(sel.feature, c.cols.feature);
    EXPECT_EQ(sel.med, c.cols.med);
}

// MITER_EXP_BRD=pairmt (notes/wide_fix_v4, item 3): the threaded screen and column selection give
// the sequential path's result to the last bit.
TEST(ExpPair, PairMtSelectionIsBitIdentical) {
    const WideCase c = make_wide();
    const double phi[2] = {1.0, 1.3};
    const std::int32_t leaf_c[2] = {1200, 1200};
    const Columns a = miter::exp_pair::select_columns(c.cols, c.bins.data(), c.n, nullptr, true,
                                                      c.n, c.leaf.data(), 2U, c.g.data(),
                                                      c.u.data(), phi, leaf_c, 5, nullptr, 0);
    for (const int nt : {1, 3, 8}) {
        const Columns b = miter::exp_pair::select_columns(c.cols, c.bins.data(), c.n, nullptr,
                                                          true, c.n, c.leaf.data(), 2U, c.g.data(),
                                                          c.u.data(), phi, leaf_c, 5, nullptr, nt);
        EXPECT_EQ(a.feature, b.feature) << nt;
        EXPECT_EQ(a.med, b.med) << nt;
    }
}

TEST(ExpPair, PairMtScreenIsBitIdentical) {
    const WideCase c = make_wide();
    const double phi[2] = {1.0, 1.3};
    const std::int32_t leaf_c[2] = {1200, 1200};
    Columns sub; // 90 columns (>= 64: every threaded loop of the screen runs threaded)
    for (std::size_t j = 0; j < 90U; ++j) {
        const std::size_t f = (j * 7U) % c.p;
        sub.feature.push_back(c.cols.feature[f]);
        sub.med.push_back(c.cols.med[f]);
        sub.nan_bin.push_back(c.cols.nan_bin[f]);
    }
    const auto a = miter::exp_pair::screen(sub, c.bins.data(), c.n, nullptr, true, c.n,
                                           c.leaf.data(), 2U, c.g.data(), c.u.data(), phi, leaf_c,
                                           5, 0);
    for (const int nt : {1, 3, 8}) {
        const auto b = miter::exp_pair::screen(sub, c.bins.data(), c.n, nullptr, true, c.n,
                                               c.leaf.data(), 2U, c.g.data(), c.u.data(), phi,
                                               leaf_c, 5, nt);
        EXPECT_EQ(a.u, b.u) << nt; // exact: the same sums in the same order
        EXPECT_EQ(a.found, b.found) << nt;
        EXPECT_EQ(a.feature, b.feature) << nt;
        EXPECT_EQ(a.feature2, b.feature2) << nt;
        EXPECT_EQ(a.bin, b.bin) << nt;
    }
}

// MITER_EXP_BRD=wpair (item 2): the seed names both columns of the winning pair.
TEST(ExpPair, SeedNamesBothColumnsOfThePair) {
    const auto s = run(make_case(0));
    ASSERT_TRUE(s.has2);
    EXPECT_EQ(s.feature, 0U);
    EXPECT_EQ(s.feature2, 2U); // g = 0.6 s0 s2 + ...
    EXPECT_EQ(s.bin2, make_case(0).cols.med[2]);
}
