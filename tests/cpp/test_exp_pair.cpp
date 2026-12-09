// MITER_EXP_BRD=pair (research switch, off by default): parity of the within-leaf 2-way screen with
// the prototype's walsh_pair_screen (notes/gemini_brd_v2/sim_brd_v2.py, numeric part). Reference
// values: notes/miter_v2/port3/pair_ref.py on the same deterministic inputs.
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
    std::vector<std::uint8_t> leaf;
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
        c.leaf.push_back(static_cast<std::uint8_t>(i % 2U));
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
