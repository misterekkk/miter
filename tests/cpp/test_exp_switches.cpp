// Research switches read from the environment at each symmetric fit: MITER_EXP_UGAIN's Q
// histograms under histogram subtraction.
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include <vector>

#include "core/histogram.hpp"
#include "core/symmetric_internal.hpp"

namespace {

TEST(ExpUgainTest, QHistogramBySubtractionEqualsDirectSums) {
    // Two levels of a symmetric tree on random rows. Level 1 (2 leaves) is built directly and kept
    // as the parent; level 2 (4 leaves) from the small children's rows plus parent - small. With
    // dyadic gradients every sum is exact, so the two must agree bit for bit.
    constexpr std::size_t n = 997;
    constexpr std::size_t stride = 9;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> bin(0, static_cast<int>(stride) - 1);
    std::uniform_int_distribution<int> side(0, 1);
    std::uniform_int_distribution<int> gi(-40, 40);
    std::vector<std::uint8_t> col(n);
    std::vector<std::uint8_t> id1(n);
    std::vector<std::uint8_t> id2(n);
    std::vector<float> g(n);
    std::vector<float> g2(n);
    std::vector<std::uint32_t> rows(n);
    for (std::size_t t = 0; t < n; ++t) {
        col[t] = static_cast<std::uint8_t>(bin(rng));
        id1[t] = static_cast<std::uint8_t>(side(rng));
        // Leaf 3's children: all rows of parent 1 go right except a few (a small, non-empty side).
        const int s2 = (id1[t] == 1U) ? ((t % 13U == 0U) ? 0 : 1) : side(rng);
        id2[t] = static_cast<std::uint8_t>((id1[t] << 1U) | static_cast<unsigned>(s2));
        g[t] = static_cast<float>(gi(rng)) / 8.0F;
        g2[t] = g[t] * g[t];
        rows[t] = static_cast<std::uint32_t>(t);
    }
    std::vector<miter::HistBin> parent(2 * stride);
    miter::sym_detail::ugain_build_qhist(col.data(), rows.data(), n, true, id1.data(), g2.data(),
                                         2U, stride, parent.data());

    std::int32_t leaf_c[4] = {};
    for (std::size_t t = 0; t < n; ++t) {
        ++leaf_c[id2[t]];
    }
    std::uint8_t small_bit[2] = {};
    for (std::size_t p = 0; p < 2U; ++p) {
        small_bit[p] = (leaf_c[2U * p] <= leaf_c[2U * p + 1U]) ? 0U : 1U;
    }
    std::vector<std::uint32_t> s_rows;
    std::vector<std::uint8_t> s_pairs;
    std::vector<float> s_g;
    for (std::size_t t = 0; t < n; ++t) {
        const std::uint8_t l = id2[t];
        if ((l & 1U) == small_bit[l >> 1U]) {
            s_rows.push_back(static_cast<std::uint32_t>(t));
            s_pairs.push_back(static_cast<std::uint8_t>(l >> 1U));
            s_g.push_back(g[t]);
        }
    }
    std::vector<miter::HistBin> sub(4 * stride);
    miter::sym_detail::ugain_build_qhist_small(col.data(), s_rows.data(), s_pairs.data(),
                                               s_g.data(), s_rows.size(), 2U, stride, sub.data());
    miter::sym_detail::reconstruct_sym_hist_from_small(sub.data(), parent.data(), small_bit, 2U,
                                                       stride, leaf_c);

    std::vector<miter::HistBin> direct(4 * stride);
    miter::sym_detail::ugain_build_qhist(col.data(), rows.data(), n, true, id2.data(), g2.data(),
                                         4U, stride, direct.data());
    for (std::size_t i = 0; i < 4U * stride; ++i) {
        EXPECT_EQ(sub[i].g, direct[i].g) << "bin " << i;
        EXPECT_EQ(sub[i].h, 0.0);
        EXPECT_EQ(sub[i].c, 0);
    }
}

} // namespace
