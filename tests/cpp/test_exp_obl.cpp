// MITER_EXP_BRD=obl (research switch, off by default): the BRD v2.1 whitened oblique direction
// with exact integer projections (src/core/exp_obl.hpp).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "core/exp_obl.hpp"
#include "core/oblique.hpp"
#include "core/rng.hpp"
#include "data/quantizer.hpp"

namespace eo = miter::exp_obl;

// Whitening against numpy (np.linalg.eigh; notes/miter_v2/PORT_W1.md §W3): a 3 x 3 correlation, a
// nearly collinear pair, and a singular pair where the eigenvalue floor 1e-4 acts (eps = 0).
TEST(ExpObl, WhitenMatchesNumpy) {
    const double R3[9] = {1.0, 0.8, -0.3, 0.8, 1.0, 0.1, -0.3, 0.1, 1.0};
    const double u3[3] = {0.5, -1.2, 0.7};
    const double want3[3] = {0.6076344125147211, -0.7044926768654286, 0.3667021802101437};
    double w[3];
    eo::whiten_direction(R3, u3, 3, 1e-3, 1e-4, w);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(w[i], want3[i], 1e-12) << i;
    }
    const double R2[4] = {1.0, 0.999, 0.999, 1.0};
    const double u2[2] = {1.0, 0.3};
    const double want2[2] = {0.7473460765694458, -0.6644349793894477};
    eo::whiten_direction(R2, u2, 2, 1e-3, 1e-4, w);
    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(w[i], want2[i], 1e-12) << i;
    }
    const double Rs[4] = {1.0, 1.0, 1.0, 1.0};
    const double us[2] = {0.2, 1.0};
    const double wants[2] = {-0.699567431625194, 0.7145665879463786};
    eo::whiten_direction(Rs, us, 2, 0.0, 1e-4, w);
    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(w[i], wants[i], 1e-10) << i;
    }
    // Identity correlation: the direction is u normalised.
    const double I2[4] = {1.0, 0.0, 0.0, 1.0};
    eo::whiten_direction(I2, u2, 2, 0.0, 1e-4, w);
    EXPECT_NEAR(w[0], 1.0 / std::sqrt(1.09), 1e-14);
    EXPECT_NEAR(w[1], 0.3 / std::sqrt(1.09), 1e-14);
}

namespace {

std::vector<std::int16_t> codes_matrix(std::size_t n, std::uint64_t seed) {
    // Three correlated columns of q16 codes (column-major), with a few NaN codes and many exact
    // duplicate rows (rows i and i + n/2 equal).
    std::vector<std::int16_t> c(3 * n);
    miter::CounterRng rng(seed, 0U, 0U, 0U, 0U);
    for (std::size_t i = 0; i < n / 2; ++i) {
        const double a = rng.next_normal();
        const double b = 0.9 * a + 0.4 * rng.next_normal();
        const double d = rng.next_normal();
        const double v[3] = {a, b, d};
        for (std::size_t j = 0; j < 3; ++j) {
            auto q =
                static_cast<std::int16_t>(std::clamp(std::lround(v[j] * 6000.0), -32767L, 32767L));
            if (j == 2 && i % 17 == 3) {
                q = miter::kQ16SignedNanCode;
            }
            c[j * n + i] = q;
            c[j * n + i + n / 2] = q;
        }
    }
    return c;
}

} // namespace

// Code-space weights: the int64 sum of the quantised weights times the codes orders the rows as
// the unit-SD projection w . z does (up to the int16 rounding), and duplicated rows get the same
// projection and the same hybrid bin.
TEST(ExpObl, ExactIntegerProjection) {
    const std::size_t n = 2000;
    const auto codes = codes_matrix(n, 7U);
    eo::Whitener wh;
    const std::vector<std::uint32_t> elig = {0U, 1U, 2U};
    wh.build(codes.data(), n, 3U, elig, miter::kQ16SignedNanCode);
    ASSERT_TRUE(wh.built);
    EXPECT_GT(wh.corr_of(0U, 1U), 0.85);
    EXPECT_NEAR(wh.corr_of(0U, 1U), wh.pair(0U, 1U), 1e-15);
    const double u[2] = {0.7, -1.1};
    const double R[4] = {1.0, wh.corr_of(0U, 1U), wh.corr_of(1U, 0U), 1.0};
    double wz[2];
    eo::whiten_direction(R, u, 2, eo::kWhitenEps, eo::kEigenFloor, wz);
    double wc[2] = {wz[0] / wh.sd[0], wz[1] / wh.sd[1]};
    std::int16_t wq[2];
    ASSERT_TRUE(miter::quantize_oblique_weights(wc, 2, wq));
    std::vector<std::int64_t> proj(n);
    std::vector<double> fz(n);
    for (std::size_t i = 0; i < n; ++i) {
        proj[i] = static_cast<std::int64_t>(wq[0]) * codes[i] +
                  static_cast<std::int64_t>(wq[1]) * codes[n + i];
        fz[i] = wz[0] * wh.z_of(0U, codes[i]) + wz[1] * wh.z_of(1U, codes[n + i]);
    }
    // Affine: proj = a fz + b up to the weights' rounding (relative 2^-14).
    double sxy = 0.0;
    double sxx = 0.0;
    double mx = 0.0;
    double my = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        mx += fz[i];
        my += static_cast<double>(proj[i]);
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        sxy += (fz[i] - mx) * (static_cast<double>(proj[i]) - my);
        sxx += (fz[i] - mx) * (fz[i] - mx);
    }
    const double a = sxy / sxx;
    double max_dev = 0.0;
    double spread = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_dev =
            std::max(max_dev, std::fabs(static_cast<double>(proj[i]) - my - a * (fz[i] - mx)));
        spread = std::max(spread, std::fabs(static_cast<double>(proj[i]) - my));
    }
    EXPECT_LT(max_dev, 1e-3 * spread);
    // Duplicated rows: equal integer projections, equal bins.
    std::vector<std::int64_t> vals(proj);
    std::int64_t qe[miter::kObliqueBins];
    const std::size_t ne = eo::obl_hybrid_edges(vals.data(), n, qe, miter::kObliqueBins);
    EXPECT_GE(ne, 31U);
    EXPECT_LE(ne, 38U);
    for (std::size_t i = 0; i < n / 2; ++i) {
        ASSERT_EQ(proj[i], proj[i + n / 2]);
        EXPECT_EQ(miter::oblique_qbin_index64(qe, proj[i]),
                  miter::oblique_qbin_index64(qe, proj[i + n / 2]));
    }
}

// Hybrid edges (the prototype's oblique_hybrid_edges on integers): strictly increasing, above the
// minimum, the 31 equal-count values plus the equal-width steps that land in a gap; the bin of p
// is the number of edges <= p; heavy tails get equal-width edges in the tail.
TEST(ExpObl, HybridEdges) {
    std::vector<std::int64_t> v;
    for (std::int64_t i = 0; i < 1000; ++i) {
        v.push_back(i % 100);
    }
    v.push_back(100000); // one far tail value
    std::vector<std::int64_t> s(v);
    std::int64_t qe[miter::kObliqueBins];
    const std::size_t ne = eo::obl_hybrid_edges(s.data(), s.size(), qe, miter::kObliqueBins);
    ASSERT_GT(ne, 0U);
    EXPECT_GT(qe[0], 0);
    for (std::size_t i = 1; i < ne; ++i) {
        EXPECT_LT(qe[i - 1], qe[i]);
    }
    for (std::size_t i = ne; i < static_cast<std::size_t>(miter::kObliqueBins); ++i) {
        EXPECT_EQ(qe[i], 100001);
    }
    // The tail value gets its own bin (an equal-width step above the bulk).
    EXPECT_EQ(qe[ne - 1], 100000);
    EXPECT_EQ(miter::oblique_qbin_index64(qe, 100000), ne);
    EXPECT_EQ(miter::oblique_qbin_index64(qe, 0), 0U);
    // One distinct value: no edge.
    std::vector<std::int64_t> one(10, 5);
    EXPECT_EQ(eo::obl_hybrid_edges(one.data(), one.size(), qe, miter::kObliqueBins), 0U);
    EXPECT_EQ(miter::oblique_qbin_index64(qe, 5), 0U);
}

// AUDIT_W23 P-3.3: an exact duplicate pair (R = all ones), u = (1, 0). With eps = 1e-3 the
// expected w is proportional to (a + b, a - b), a = 1 / sqrt(2.001), b = 1 / sqrt(0.001) (numpy:
// 0.72273, -0.69113); with eps = 0 the floor 1e-4 takes over (0.71209, -0.70209). Kills "eps
// ignored" and "eps = 0" mutations and makes the floor observable.
TEST(ExpObl, WhitenDuplicatePair) {
    const double R[4] = {1.0, 1.0, 1.0, 1.0};
    const double u[2] = {1.0, 0.0};
    double w[2];
    eo::whiten_direction(R, u, 2, eo::kWhitenEps, eo::kEigenFloor, w);
    EXPECT_NEAR(w[0], 0.7227336475639026, 1e-12);
    EXPECT_NEAR(w[1], -0.6911266705018528, 1e-12);
    eo::whiten_direction(R, u, 2, 0.0, eo::kEigenFloor, w);
    EXPECT_NEAR(w[0], 0.7120889791845902, 1e-10);
    EXPECT_NEAR(w[1], -0.7020892291752155, 1e-10);
}

// AUDIT_W23 P-3.2: the Whitener on a 6 x 3 code matrix with NaN codes in three rows: mean and
// population SD over the non-NaN rows, correlation of the unit-SD codes with NaN rows at z = 0
// (numpy reference). Kills "NaN rows not at z = 0" and "NaN codes in mean / SD".
TEST(ExpObl, WhitenerNanRows) {
    constexpr std::int16_t kNan = miter::kQ16SignedNanCode;
    const std::int16_t cols[18] = {100, 200,  150,  kNan, 400, 50,  // column 0
                                   -5,  kNan, 40,   10,   20,  -30, // column 1
                                   7,   9,    kNan, 3,    1,   8};  // column 2
    eo::Whitener wh;
    wh.build(cols, 6U, 3U, {0U, 1U, 2U}, kNan);
    EXPECT_NEAR(wh.mean[0], 180.0, 1e-12);
    EXPECT_NEAR(wh.sd[0], 120.83045973594572, 1e-10);
    EXPECT_NEAR(wh.mean[1], 7.0, 1e-12);
    EXPECT_NEAR(wh.sd[1], 23.57965224510319, 1e-10);
    EXPECT_NEAR(wh.mean[2], 5.6, 1e-12);
    EXPECT_NEAR(wh.sd[2], 3.0724582991474434, 1e-10);
    EXPECT_NEAR(wh.corr_of(0, 1), 0.5363021407777695, 1e-12);
    EXPECT_NEAR(wh.corr_of(0, 2), -0.7369765480118617, 1e-12);
    EXPECT_NEAR(wh.corr_of(1, 2), -0.47813935395424273, 1e-12);
}

// AUDIT_W23 P-5: the correlation matrix filled in parallel equals the serial one bit for bit.
TEST(ExpObl, WhitenerParallelBuildIdentical) {
    const std::size_t n = 8000U;
    const std::size_t p = 12U;
    std::vector<std::int16_t> codes(n * p);
    std::uint64_t s = 12345U;
    for (auto& c : codes) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        c = static_cast<std::int16_t>(static_cast<std::int64_t>(s >> 49U) - 16000);
    }
    for (std::size_t i = 0; i < n; ++i) { // correlated pair 0, 1
        codes[n + i] = static_cast<std::int16_t>(codes[i] / 2 + codes[n + i] / 4);
    }
    std::vector<std::uint32_t> elig(p);
    for (std::size_t j = 0; j < p; ++j) {
        elig[j] = static_cast<std::uint32_t>(j);
    }
    eo::Whitener a;
    eo::Whitener b;
    a.build(codes.data(), n, p, elig, miter::kQ16SignedNanCode, 1);
    b.build(codes.data(), n, p, elig, miter::kQ16SignedNanCode, 4);
    ASSERT_EQ(a.corr.size(), p * p);
    for (std::size_t i = 0; i < p * p; ++i) {
        EXPECT_EQ(a.corr[i], b.corr[i]) << i;
    }
    EXPECT_GT(a.corr[1], 0.5);
}

// AUDIT_W23 P-3.5: a tie exactly at an equal-width step (values 0 x 5, 1000 x 5, 8000: the first
// step is 1000): edge 1000 must be present, in the sorted and in the O(n) routine.
TEST(ExpObl, HybridEdgesTieAtStep) {
    std::vector<std::int64_t> v = {0, 0, 0, 0, 0, 1000, 1000, 1000, 1000, 1000, 8000};
    for (int path = 0; path < 2; ++path) {
        std::vector<std::int64_t> vals = v;
        std::vector<std::int64_t> tmp(v.size());
        std::int64_t qe[64];
        const std::size_t ne = (path == 0)
                                   ? eo::obl_hybrid_edges(vals.data(), vals.size(), qe, 64U)
                                   : eo::obl_hybrid_edges_unsorted(vals.data(), tmp.data(),
                                                                   vals.size(), 0, 8000, qe, 64U);
        ASSERT_GE(ne, 1U) << path;
        EXPECT_NE(std::find(qe, qe + ne, 1000), qe + ne) << path;
    }
}

// AUDIT_W23 P-2: obl_hybrid_edges_unsorted gives the same edges, count and padding as the sorting
// routine on 6,000 random arrays (sizes 1..5,000, few or many distinct values, heavy tails).
TEST(ExpObl, HybridEdgesUnsortedEqualsSorted) {
    std::uint64_t s = 99U;
    const auto next = [&s]() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return s >> 11U;
    };
    for (int it = 0; it < 6000; ++it) {
        const std::size_t nv = 1U + static_cast<std::size_t>(next() % 5000U);
        const int kind = static_cast<int>(next() % 4U);
        std::vector<std::int64_t> v(nv);
        for (auto& x : v) {
            const auto r = static_cast<std::int64_t>(next() % 2000000U) - 1000000;
            x = (kind == 0)   ? r % 7                                       // few distinct values
                : (kind == 1) ? r                                           // many
                : (kind == 2) ? ((next() % 50U == 0U) ? r * 900 : r % 1000) // far tail
                              : r / 1000 * 1000;                            // ties on a lattice
        }
        std::vector<std::int64_t> a = v;
        std::vector<std::int64_t> b = v;
        std::vector<std::int64_t> tmp(nv);
        const auto [mn, mx] = std::minmax_element(v.begin(), v.end());
        std::int64_t qa[64];
        std::int64_t qb[64];
        const std::size_t na = eo::obl_hybrid_edges(a.data(), nv, qa, 64U);
        const std::size_t nb =
            eo::obl_hybrid_edges_unsorted(b.data(), tmp.data(), nv, *mn, *mx, qb, 64U);
        ASSERT_EQ(na, nb) << it;
        for (std::size_t i = 0; i < 64U; ++i) {
            ASSERT_EQ(qa[i], qb[i]) << it << " " << i;
        }
    }
}

// AUDIT_W23 P-3.1: the code-space weights (whitened direction / code SD) against numpy, with code
// SDs 1 : 13 : 0.2 (kills a dropped, multiplied or misindexed SD and a skipped whitening).
TEST(ExpObl, CodeWeightsMatchNumpy) {
    const double R[9] = {1.0, 0.6, 0.2, 0.6, 1.0, -0.3, 0.2, -0.3, 1.0};
    const double u[3] = {0.3, -1.1, 0.7};
    const double sd[3] = {1.0, 13.0, 0.2};
    double w[3];
    eo::code_weights(R, u, 3, sd, w);
    EXPECT_NEAR(w[0], 0.47373043530420633, 1e-12);
    EXPECT_NEAR(w[1], -0.06578008200714756, 1e-12);
    EXPECT_NEAR(w[2], 1.0525354120878103, 1e-12);
    const double R2[4] = {1.0, 0.999, 0.999, 1.0};
    const double u2[2] = {1.0, 0.4};
    const double sd2[2] = {2.5, 0.5};
    double w2[2];
    eo::code_weights(R2, u2, 2, sd2, w2);
    EXPECT_NEAR(w2[0], 0.3028892676042575, 1e-12);
    EXPECT_NEAR(w2[1], -1.3063124776461073, 1e-12);
}
