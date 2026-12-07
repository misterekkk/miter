// fit(groups=) M5 (core/exp_re.hpp): EM variance components, BLUP offsets, the whitening share and
// the joint (Schur) Newton leaf values.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/exp_re.hpp"

namespace {

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    (void)_putenv_s(key, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        (void)unsetenv(key); // NOLINT(concurrency-mt-unsafe)
    } else {
        (void)setenv(key, value, 1); // NOLINT(concurrency-mt-unsafe)
    }
#endif
}

using miter::exp_re::Mode;
using miter::exp_re::RandomEffects;

struct Sim {
    std::vector<std::uint32_t> grp;
    std::vector<double> y;
    std::vector<double> f;
    std::vector<double> b;
};

// y = b_g + e, K groups of m rows, Var b = tau2, Var e = phi.
Sim simulate(std::uint32_t K, std::uint32_t m, double tau2, double phi, std::uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nb(0.0, std::sqrt(tau2));
    std::normal_distribution<double> ne(0.0, std::sqrt(phi));
    Sim s;
    s.b.resize(K);
    for (std::uint32_t k = 0; k < K; ++k) {
        s.b[k] = nb(rng);
        for (std::uint32_t j = 0; j < m; ++j) {
            s.grp.push_back(k);
            s.y.push_back(s.b[k] + ne(rng));
            s.f.push_back(0.0);
        }
    }
    return s;
}

TEST(ExpRe, ModeFromEnv) {
    set_env("MITER_EXP_GT_M5", nullptr);
    EXPECT_EQ(miter::exp_re::mode_from_env(), Mode::Off);
    set_env("MITER_EXP_GT_M5", "whiten");
    EXPECT_EQ(miter::exp_re::mode_from_env(), Mode::Whiten);
    set_env("MITER_EXP_GT_M5", "schur");
    EXPECT_EQ(miter::exp_re::mode_from_env(), Mode::Schur);
    set_env("MITER_EXP_GT_M5", "wihten");
    EXPECT_THROW((void)miter::exp_re::mode_from_env(), std::invalid_argument);
    set_env("MITER_EXP_GT_M5", nullptr);
}

TEST(ExpRe, EmRecoversVarianceComponentsAndBlup) {
    const Sim s = simulate(400U, 10U, 0.5, 1.0, 7U);
    RandomEffects re;
    re.init(Mode::Whiten, true, s.grp, 400U, s.f, s.y, {});
    re.update(s.f, s.y, {}, 200);
    EXPECT_NEAR(re.tau2, 0.5, 0.12);
    EXPECT_NEAR(re.phi, 1.0, 0.08);
    // Squared loss: b_g is the shrunk group mean sum r / (n_g + lambda).
    double num = 0.0;
    for (std::size_t i = 0; i < 10U; ++i) {
        num += s.y[i];
    }
    EXPECT_NEAR(re.b[0], num / (10.0 + re.phi / re.tau2), 1e-9);
    // Whitening share 1 / (1 + sqrt(s)).
    const double sh = re.lambda / (10.0 + re.lambda);
    EXPECT_NEAR(re.split_share(0U), 1.0 / (1.0 + std::sqrt(sh)), 1e-12);
}

TEST(ExpRe, NoGroupEffectGivesZeroOffsets) {
    const Sim s = simulate(300U, 8U, 0.0, 1.0, 3U);
    RandomEffects re;
    re.init(Mode::Whiten, true, s.grp, 300U, s.f, s.y, {});
    re.update(s.f, s.y, {}, 500);
    double mx = 0.0;
    for (const double v : re.b) {
        mx = std::max(mx, std::abs(v));
    }
    EXPECT_LT(re.tau2, 0.02);
    EXPECT_LT(mx, 0.15);
}

TEST(ExpRe, SingletonsAndOneGroupStayOff) {
    const Sim s = simulate(50U, 1U, 1.0, 1.0, 1U);
    RandomEffects re;
    re.init(Mode::Whiten, true, s.grp, 50U, s.f, s.y, {});
    re.update(s.f, s.y, {}, 10);
    EXPECT_EQ(re.tau2, 0.0);
    for (const double v : re.b) {
        EXPECT_EQ(v, 0.0);
    }
    std::vector<std::uint32_t> one(s.grp.size(), 0U);
    RandomEffects re1;
    re1.init(Mode::Whiten, true, one, 1U, s.f, s.y, {});
    re1.update(s.f, s.y, {}, 10);
    EXPECT_EQ(re1.tau2, 0.0);
}

TEST(ExpRe, GroupLevelLabelKeepsPhiPositive) {
    // Every row of a group has the same label (pseudo-replication): phi stays > 0 (its prior).
    Sim s = simulate(100U, 5U, 1.0, 0.0, 5U);
    RandomEffects re;
    re.init(Mode::Whiten, true, s.grp, 100U, s.f, s.y, {});
    re.update(s.f, s.y, {}, 50);
    EXPECT_GT(re.phi, 0.0);
    EXPECT_GT(re.tau2, 0.3);
    EXPECT_GT(re.split_share(0U), 0.5);
    EXPECT_LT(re.split_share(0U), 1.0);
}

// The joint Newton step in (w, b) by brute force: minimise the quadratic
// sum_i [g_i (w_l(i) + db_k(i)) + h_i (w + db)^2 / 2] + sum_k lambda (b_k + db_k)^2 / 2
// + sum_l lam' w_l^2 / 2 over (w, db), dense (L + K) system.
TEST(ExpRe, SchurMatchesJointNewton) {
    const std::uint32_t K = 12U;
    const std::size_t L = 4U;
    const Sim s = simulate(K, 6U, 0.8, 0.5, 11U);
    const std::size_t n = s.y.size();
    RandomEffects re;
    re.init(Mode::Schur, true, s.grp, K, s.f, s.y, {});
    re.update(s.f, s.y, {}, 30);
    std::mt19937_64 rng(2U);
    std::vector<std::uint8_t> leaf(n);
    std::vector<float> g(n);
    std::vector<float> h(n, 1.0F);
    for (std::size_t i = 0; i < n; ++i) {
        leaf[i] = static_cast<std::uint8_t>(rng() % L);
        // gradient at F + b for squared loss (+ a leaf signal so w != 0)
        g[i] = static_cast<float>(s.f[i] + re.b[s.grp[i]] - s.y[i] + 0.3 * leaf[i]);
    }
    const double lam = 1.0;
    std::vector<double> w(L);
    ASSERT_TRUE(miter::exp_re::schur_leaf_values(re, leaf.data(), nullptr, n, g.data(), h.data(), L,
                                                 lam, w.data()));
    // Brute force: A x = -c with x = (w, db).
    const std::size_t D = L + K;
    std::vector<double> A(D * D, 0.0);
    std::vector<double> c(D, 0.0);
    std::vector<double> hl(L, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t l = leaf[i];
        const std::size_t k = L + s.grp[i];
        A[l * D + l] += h[i];
        A[k * D + k] += h[i];
        A[l * D + k] += h[i];
        A[k * D + l] += h[i];
        c[l] += g[i];
        c[k] += g[i];
        hl[l] += h[i];
    }
    for (std::uint32_t k = 0; k < K; ++k) {
        A[(L + k) * D + (L + k)] += re.lambda;
        c[L + k] += re.lambda * re.b[k];
    }
    // lam on the leaf curvature: Schur S_ll gets lam * S_ll / H_l; the brute force uses the same
    // per-leaf penalty, computed from the Schur diagonal.
    std::vector<double> sdiag(L, 0.0);
    for (std::size_t l = 0; l < L; ++l) {
        sdiag[l] = hl[l];
    }
    for (std::uint32_t k = 0; k < K; ++k) {
        std::vector<double> hk(L, 0.0);
        double hs = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (s.grp[i] == k) {
                hk[leaf[i]] += h[i];
                hs += h[i];
            }
        }
        for (std::size_t l = 0; l < L; ++l) {
            sdiag[l] -= hk[l] * hk[l] / (hs + re.lambda);
        }
    }
    for (std::size_t l = 0; l < L; ++l) {
        A[l * D + l] += lam * sdiag[l] / hl[l];
    }
    // Gaussian elimination.
    std::vector<double> x(D);
    for (std::size_t i = 0; i < D; ++i) {
        x[i] = -c[i];
    }
    for (std::size_t p = 0; p < D; ++p) {
        for (std::size_t r = p + 1U; r < D; ++r) {
            const double f = A[r * D + p] / A[p * D + p];
            for (std::size_t q = p; q < D; ++q) {
                A[r * D + q] -= f * A[p * D + q];
            }
            x[r] -= f * x[p];
        }
    }
    for (std::size_t p = D; p-- > 0U;) {
        double v = x[p];
        for (std::size_t q = p + 1U; q < D; ++q) {
            v -= A[p * D + q] * x[q];
        }
        x[p] = v / A[p * D + p];
    }
    for (std::size_t l = 0; l < L; ++l) {
        EXPECT_NEAR(w[l], x[l], 1e-6 * (1.0 + std::abs(x[l])));
    }
}

TEST(ExpRe, SchurGroupLevelLeafMovesAtFullStep) {
    // Each group sits wholly in one leaf: the plain Newton value of the offset gradients is shrunk
    // by s = lambda / (n + lambda); the joint step is the GLS mean of the leaf's group residuals.
    const std::uint32_t K = 20U;
    const Sim s = simulate(K, 10U, 1.0, 1.0, 4U);
    const std::size_t n = s.y.size();
    std::vector<double> y = s.y;
    std::vector<std::uint8_t> leaf(n);
    for (std::size_t i = 0; i < n; ++i) {
        leaf[i] = static_cast<std::uint8_t>(s.grp[i] % 2U);
        y[i] += (leaf[i] != 0U) ? 2.0 : -2.0; // a group-level fixed effect F has not learnt
    }
    RandomEffects re;
    re.init(Mode::Schur, true, s.grp, K, s.f, y, {});
    re.update(s.f, y, {}, 1);
    std::vector<float> g(n);
    std::vector<float> h(n, 1.0F);
    double plain[2] = {0.0, 0.0};
    double cnt[2] = {0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        g[i] = static_cast<float>(re.b[s.grp[i]] - y[i]);
        plain[leaf[i]] += g[i];
        cnt[leaf[i]] += 1.0;
    }
    std::vector<double> w(2);
    ASSERT_TRUE(miter::exp_re::schur_leaf_values(re, leaf.data(), nullptr, n, g.data(), h.data(),
                                                 2U, 0.0, w.data()));
    double ym[2] = {0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        ym[leaf[i]] += y[i] / cnt[leaf[i]];
    }
    // Equal group sizes: the GLS mean is the plain mean of the leaf's rows.
    EXPECT_NEAR(w[0], ym[0], 1e-6);
    EXPECT_NEAR(w[1], ym[1], 1e-6);
    EXPECT_LT(std::abs(-plain[1] / cnt[1]), 0.5 * std::abs(ym[1]));
}

TEST(ExpRe, CreConstraintHoldsAndRemovesConfoundedPart) {
    // b_g = 2 * c_g + u_g with c a group covariate: under cre, sum_g b_g c_g = 0 = sum_g b_g and
    // the effects keep only u.
    const std::uint32_t K = 200U;
    Sim s = simulate(K, 8U, 0.3, 0.5, 21U);
    std::vector<double> cov(K);
    std::mt19937_64 rng(5U);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (std::uint32_t k = 0; k < K; ++k) {
        cov[k] = nd(rng);
    }
    for (std::size_t i = 0; i < s.y.size(); ++i) {
        s.y[i] += 2.0 * cov[s.grp[i]];
    }
    RandomEffects re;
    re.init(Mode::Whiten, true, s.grp, K, s.f, s.y, {});
    re.cre = true;
    re.set_covariates(cov, 1U);
    re.update(s.f, s.y, {}, 100);
    double sb = 0.0;
    double sbc = 0.0;
    for (std::uint32_t k = 0; k < K; ++k) {
        sb += re.b[k];
        sbc += re.b[k] * cov[k];
    }
    EXPECT_NEAR(sb, 0.0, 1e-6);
    EXPECT_NEAR(sbc, 0.0, 1e-6);
    EXPECT_LT(re.tau2, 0.6); // u only (0.3), not 4 + 0.3
}

TEST(ExpRe, RemlTau2CountsOnlyTheFreeDimensions) {
    // 40 groups, 24 pure-noise group covariates (+ the constant): the constraint takes 25 of the
    // 40 directions of b. The ML-type tau2 (training) is biased low; the reported REML-type
    // reml_tau2() over the 15 free dimensions is not, and reporting it leaves the fit alone.
    const std::uint32_t K = 40U;
    const std::size_t q = 24U;
    double ml = 0.0;
    double reml = 0.0;
    const int reps = 20;
    for (int r = 0; r < reps; ++r) {
        Sim s = simulate(K, 20U, 1.0, 1.0, 100U + static_cast<std::uint32_t>(r));
        std::vector<double> cov(K * q);
        std::mt19937_64 rng(7U + static_cast<std::uint32_t>(r));
        std::normal_distribution<double> nd(0.0, 1.0);
        for (double& c : cov) {
            c = nd(rng);
        }
        RandomEffects re;
        re.init(Mode::Offset, true, s.grp, K, s.f, s.y, {});
        re.cre = true;
        re.set_covariates(cov, q);
        re.update(s.f, s.y, {}, 200);
        const std::vector<double> b = re.b;
        const double t = re.tau2;
        ml += t / reps;
        reml += re.reml_tau2() / reps;
        EXPECT_EQ(re.b, b);
        EXPECT_EQ(re.tau2, t);
    }
    EXPECT_LT(ml, 0.7);
    EXPECT_GT(reml, 0.75);
    EXPECT_LT(reml, 1.3);
}

TEST(ExpRe, CreSchurOnCovariateDirectionIsPlainNewton) {
    // Groups lie wholly in leaf (k % 2) and the covariate is that parity: b cannot move along the
    // leaf contrast nor the mean, so the joint step is the plain Newton step of the gradients.
    const std::uint32_t K = 30U;
    const Sim s = simulate(K, 5U, 1.0, 1.0, 8U);
    const std::size_t n = s.y.size();
    std::vector<double> cov(K);
    for (std::uint32_t k = 0; k < K; ++k) {
        cov[k] = (k % 2U == 0U) ? -1.0 : 1.0;
    }
    RandomEffects re;
    re.init(Mode::Schur, true, s.grp, K, s.f, s.y, {});
    re.cre = true;
    re.set_covariates(cov, 1U);
    re.update(s.f, s.y, {}, 20);
    std::vector<std::uint8_t> leaf(n);
    std::vector<float> g(n);
    std::vector<float> h(n, 1.0F);
    double gs[2] = {0.0, 0.0};
    double hs[2] = {0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        leaf[i] = static_cast<std::uint8_t>(s.grp[i] % 2U);
        g[i] = static_cast<float>(re.b[s.grp[i]] - s.y[i] + 0.5);
        gs[leaf[i]] += g[i];
        hs[leaf[i]] += 1.0;
    }
    std::vector<double> w(2);
    ASSERT_TRUE(miter::exp_re::schur_leaf_values(re, leaf.data(), nullptr, n, g.data(), h.data(),
                                                 2U, 0.0, w.data()));
    EXPECT_NEAR(w[0], -gs[0] / hs[0], 1e-6);
    EXPECT_NEAR(w[1], -gs[1] / hs[1], 1e-6);
}

} // namespace

TEST(ExpRe, MulticlassEffectsPerClass) {
    // Class 2's logit has a group intercept (sd 1.5); classes 0 and 1 have none.
    const std::uint32_t K = 150U;
    const std::uint32_t m = 30U;
    std::mt19937_64 rng(9U);
    std::normal_distribution<double> nb(0.0, 1.5);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::uint32_t> grp;
    std::vector<double> y;
    for (std::uint32_t k = 0; k < K; ++k) {
        const double b2 = nb(rng);
        const double e0 = 1.0;
        const double e1 = 1.0;
        const double e2 = std::exp(b2);
        for (std::uint32_t j = 0; j < m; ++j) {
            const double r = u(rng) * (e0 + e1 + e2);
            grp.push_back(k);
            y.push_back(r < e0 ? 0.0 : (r < e0 + e1 ? 1.0 : 2.0));
        }
    }
    const std::size_t n = y.size();
    std::vector<double> scores(3U * n, 0.0);
    miter::exp_re::Config cfg;
    cfg.mode = Mode::Offset;
    miter::exp_re::McRandomEffects mre;
    mre.init(cfg, grp, K, scores, y, {}, 3U, {}, 0U);
    mre.update(scores, y, {}, 200);
    ASSERT_TRUE(mre.active());
    // One shared tau2; class 2 against the others carries the group effect, so its effects are
    // the largest and track the truth (b0 = b1 = 0 for every group).
    EXPECT_DOUBLE_EQ(mre.cls[2].tau2, mre.cls[0].tau2);
    EXPECT_GT(mre.cls[2].tau2, 0.2);
    double a0 = 0.0;
    double a2 = 0.0;
    for (std::uint32_t k = 0; k < K; ++k) {
        a0 += std::abs(mre.cls[0].b[k]);
        a2 += std::abs(mre.cls[2].b[k]);
    }
    EXPECT_GT(a2, 1.5 * a0);
    std::vector<double> out;
    mre.offset_scores(scores, out);
    ASSERT_EQ(out.size(), 3U * n);
    EXPECT_DOUBLE_EQ(out[2U * n], mre.cls[2].b[grp[0]]);
}
