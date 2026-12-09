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
