// Experimental shared-tree variants (exp/mc-algo2): the full-Hessian leaf solve against numpy and
// the orthonormal sketch directions. The fits behind the switches are tested from Python
// (tests/python/test_shared_multiclass_exp.py).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

#include "core/shared_multiclass_exp.hpp"

namespace {

/// The leaf sums of the numpy reference (benchmarks/mc_algo2/fh_ref.py): m rows with logits
/// z_ik = 0.3 ((7 i + 3 k) mod 11) - [k == i mod K], weight 0.5 + 0.25 (i mod 4), class (5 i + 1)
/// mod K.
void leaf_sums(std::size_t K, std::size_t m, std::vector<double>& S, std::vector<double>& G) {
    S.assign(K * K, 0.0);
    G.assign(K, 0.0);
    std::vector<double> p(K);
    for (std::size_t i = 0; i < m; ++i) {
        double zmax = -1e300;
        for (std::size_t k = 0; k < K; ++k) {
            p[k] = 0.3 * static_cast<double>((i * 7U + k * 3U) % 11U) - (k == i % K ? 1.0 : 0.0);
            zmax = std::max(zmax, p[k]);
        }
        double sum = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            p[k] = std::exp(p[k] - zmax);
            sum += p[k];
        }
        const double w = 0.5 + static_cast<double>(i % 4U) * 0.25;
        const std::size_t y = (i * 5U + 1U) % K;
        for (std::size_t a = 0; a < K; ++a) {
            p[a] /= sum;
        }
        for (std::size_t a = 0; a < K; ++a) {
            G[a] += w * (p[a] - (a == y ? 1.0 : 0.0));
            for (std::size_t b = 0; b < K; ++b) {
                S[a * K + b] += w * ((a == b ? p[a] : 0.0) - p[a] * p[b]);
            }
        }
    }
}

struct Case {
    std::size_t K;
    std::size_t m;
    double lambda;
    std::vector<double> x; // np.linalg.solve(S + lambda I, -G)
};

} // namespace

TEST(SharedMulticlassExpTest, FullHessianSolveMatchesNumpy) {
    const std::vector<Case> cases = {
        {3, 7, 3.0, {-0.18779415794499643, 0.22036643146122373, -0.032572273516227289}},
        {5,
         40,
         0.5,
         {-1.0644903460236737, 4.1986006126174855, -1.0167901444078713, -1.3194594126859089,
          -0.79786070950004351}},
        {16,
         200,
         3.0,
         {0.45565346341295254, -0.32895918760246512, -0.20987074181137158, 0.099142076359910652,
          0.46872773884291885, -0.37341945780643687, -0.15923011457021963, 0.10736731746832526,
          0.31787833131104382, -0.44106268560942963, -0.13675338069613219, 0.24831171992685905,
          0.26705431996041007, -0.43241986955508477, -0.14159591371264313, 0.25917638408136301}},
        {16,
         5,
         1e-3,
         {3.0544404233808562, 1.4071711039309278, -0.79458439158482497, -0.98148536488186411,
          -0.95349591987981053, 1.3388556617271954, 1.2936182805530576, -0.76593411446686133,
          -0.91287559093400583, -0.82012328159554093, -0.76419115354073197, 2.3104069904726772,
          -0.91389984080143893, -0.82121475491890605, -0.7651914135414597, -0.91149663391906388}},
    };
    for (const Case& c : cases) {
        std::vector<double> S;
        std::vector<double> G;
        leaf_sums(c.K, c.m, S, G);
        std::vector<double> work(c.K * c.K);
        std::vector<double> x(c.K);
        ASSERT_TRUE(miter::full_hessian_newton_step(S.data(), G.data(), c.lambda, c.K, work.data(),
                                                    x.data()));
        double sum = 0.0;
        for (std::size_t k = 0; k < c.K; ++k) {
            EXPECT_NEAR(x[k], c.x[k], 1e-9 * (1.0 + std::abs(c.x[k]))) << "K " << c.K << " k " << k;
            sum += x[k];
        }
        // H 1 = 0 and sum_k G_k = 0, so the step stays in the zero-sum subspace.
        EXPECT_NEAR(sum, 0.0, 1e-9) << "K " << c.K;
    }
}

TEST(SharedMulticlassExpTest, SingularSystemIsRejected) {
    // lambda = 0 and a leaf with one class only: S = 0, not positive definite.
    const std::size_t K = 4;
    std::vector<double> S(K * K, 0.0);
    std::vector<double> G = {1.0, -1.0, 0.0, 0.0};
    std::vector<double> work(K * K);
    std::vector<double> x(K);
    EXPECT_FALSE(
        miter::full_hessian_newton_step(S.data(), G.data(), 0.0, K, work.data(), x.data()));
    // The softmax Hessian alone is singular (H 1 = 0); lambda > 0 makes it positive definite.
    std::vector<double> G2;
    leaf_sums(K, 30, S, G2);
    EXPECT_TRUE(
        miter::full_hessian_newton_step(S.data(), G2.data(), 1e-6, K, work.data(), x.data()));
}

TEST(SharedMulticlassExpTest, OrthoDirectionsAreAnOrthonormalZeroSumBasis) {
    for (const std::size_t K : {3U, 4U, 9U, 26U}) {
        const std::size_t m = K - 1U;
        std::vector<double> basis(K * m);
        std::vector<std::vector<double>> dirs(m, std::vector<double>(K));
        for (std::size_t j = 0; j < m; ++j) {
            miter::ortho_sketch_direction(42U, 7U, 0x5E13U, K, j, basis.data(), dirs[j].data());
        }
        const double scale2 = static_cast<double>(m);
        for (std::size_t a = 0; a < m; ++a) {
            double s = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                s += dirs[a][k];
            }
            EXPECT_NEAR(s, 0.0, 1e-9);
            for (std::size_t b = 0; b < m; ++b) {
                double dot = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    dot += dirs[a][k] * dirs[b][k];
                }
                EXPECT_NEAR(dot, a == b ? scale2 : 0.0, 1e-9) << "K " << K;
            }
        }
        // Same (seed, block) -> same basis; another block -> another one.
        std::vector<double> again(K);
        std::vector<double> other(K);
        miter::ortho_sketch_direction(42U, 7U, 0x5E13U, K, 0U, basis.data(), again.data());
        miter::ortho_sketch_direction(42U, 8U, 0x5E13U, K, 0U, basis.data(), other.data());
        EXPECT_EQ(again, dirs[0]);
        EXPECT_NE(other, dirs[0]);
    }
}
