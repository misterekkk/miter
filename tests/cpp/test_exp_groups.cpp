// fit(groups=, time=): M2 / M4 (CTR permutations, own-group exclusion) and M3 (group channels,
// level tau2, per-bin DerSimonian-Laird).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <vector>

#include "core/categorical.hpp"
#include "core/ctr.hpp"
#include "core/exp_groups.hpp"

namespace {

using miter::exp_groups::GrpBin;
using miter::exp_groups::GrpScratch;

// Pair mass of a row set by brute force: sum over pairs i != j of the same group of h_i h_j.
double brute_m(const std::vector<std::size_t>& rows, const std::vector<std::uint32_t>& grp,
               const std::vector<float>& h) {
    double m = 0.0;
    for (const std::size_t i : rows) {
        for (const std::size_t j : rows) {
            if (i != j && grp[i] == grp[j]) {
                m += static_cast<double>(h[i]) * static_cast<double>(h[j]);
            }
        }
    }
    return m;
}

struct Fixture {
    std::size_t n = 0;
    std::size_t stride = 0;
    std::size_t n_leaves = 0;
    std::vector<std::uint8_t> col;
    std::vector<std::uint8_t> leaf;
    std::vector<float> h;
    std::vector<std::uint32_t> grp;
};

Fixture make_fixture(std::size_t n, std::size_t stride, std::size_t n_leaves,
                     std::uint32_t n_groups, unsigned seed) {
    std::mt19937 rng(seed);
    Fixture f;
    f.n = n;
    f.stride = stride;
    f.n_leaves = n_leaves;
    f.col.resize(n);
    f.leaf.resize(n);
    f.h.resize(n);
    f.grp.resize(n);
    for (std::size_t t = 0; t < n; ++t) {
        f.col[t] = static_cast<std::uint8_t>(rng() % stride);
        f.leaf[t] = static_cast<std::uint8_t>(rng() % n_leaves);
        f.h[t] = 0.25F + static_cast<float>(rng() % 100) / 100.0F;
        f.grp[t] = static_cast<std::uint32_t>(rng() % n_groups);
    }
    return f;
}

TEST(ExpGroups, SweepPrefixAndRightChildMatchBruteForce) {
    const Fixture f = make_fixture(400, 9, 3, 23, 7U);
    const std::size_t nan_bin = f.stride - 1U;
    GrpScratch sc;
    sc.prepare(23, f.n);
    std::vector<GrpBin> out(f.n_leaves * f.stride);
    miter::exp_groups::grp_sweep(f.col.data(), nullptr, f.n, true, f.leaf.data(), f.h.data(),
                                 f.grp.data(), f.n_leaves, f.stride, nullptr, 0U, nan_bin, sc,
                                 out.data());
    for (std::size_t l = 0; l < f.n_leaves; ++l) {
        std::vector<std::size_t> leaf_rows;
        for (std::size_t t = 0; t < f.n; ++t) {
            if (f.leaf[t] == l) {
                leaf_rows.push_back(t);
            }
        }
        const double m_leaf = brute_m(leaf_rows, f.grp, f.h);
        double gm = 0.0;
        double gx = 0.0;
        double gz = 0.0;
        for (std::size_t b = 0; b + 1U < f.stride; ++b) {
            gm += out[l * f.stride + b].dm;
            gx += out[l * f.stride + b].x;
            gz += out[l * f.stride + b].z;
            std::vector<std::size_t> left;
            std::vector<std::size_t> right;
            std::vector<std::size_t> left_nan;
            std::vector<std::size_t> right_nan;
            for (const std::size_t t : leaf_rows) {
                const bool in = f.col[t] <= b;
                (in ? left : right).push_back(t);
                const bool in_a = in || f.col[t] == nan_bin;
                (in_a ? left_nan : right_nan).push_back(t);
            }
            const double ml = brute_m(left, f.grp, f.h);
            EXPECT_NEAR(gm, ml, 1e-9 * (1.0 + ml));
            const double mr = brute_m(right, f.grp, f.h);
            EXPECT_NEAR(m_leaf - 2.0 * gx + gm, mr, 1e-9 * (1.0 + mr));
            // NaN bin on the left of the prefix.
            const GrpBin& nb = out[l * f.stride + nan_bin];
            const double ml_a = gm + nb.ms + 2.0 * gz;
            EXPECT_NEAR(ml_a, brute_m(left_nan, f.grp, f.h), 1e-9 * (1.0 + ml_a));
            const double mr_a = m_leaf - 2.0 * (gx + nb.x) + ml_a;
            EXPECT_NEAR(mr_a, brute_m(right_nan, f.grp, f.h), 1e-9 * (1.0 + mr_a));
        }
        // ms of every bin = the bin's own pair mass.
        for (std::size_t b = 0; b < f.stride; ++b) {
            std::vector<std::size_t> rows_b;
            for (const std::size_t t : leaf_rows) {
                if (f.col[t] == b) {
                    rows_b.push_back(t);
                }
            }
            EXPECT_NEAR(out[l * f.stride + b].ms, brute_m(rows_b, f.grp, f.h), 1e-9);
        }
    }
}

TEST(ExpGroups, SweepCustomOrderGivesPrefixesOfThatOrder) {
    const Fixture f = make_fixture(300, 6, 2, 11, 3U);
    GrpScratch sc;
    sc.prepare(11, f.n);
    std::vector<GrpBin> out(f.n_leaves * f.stride);
    const std::uint8_t order[6] = {4, 1, 5, 0, 3, 2};
    miter::exp_groups::grp_sweep(f.col.data(), nullptr, f.n, true, f.leaf.data(), f.h.data(),
                                 f.grp.data(), f.n_leaves, f.stride, order, 6U, f.stride, sc,
                                 out.data());
    for (std::size_t l = 0; l < f.n_leaves; ++l) {
        std::set<std::uint8_t> taken;
        double gm = 0.0;
        for (const std::uint8_t b : order) {
            taken.insert(b);
            gm += out[l * f.stride + b].dm;
            std::vector<std::size_t> left;
            for (std::size_t t = 0; t < f.n; ++t) {
                if (f.leaf[t] == l && taken.count(f.col[t]) != 0U) {
                    left.push_back(t);
                }
            }
            EXPECT_NEAR(gm, brute_m(left, f.grp, f.h), 1e-9 * (1.0 + gm));
        }
    }
}

TEST(ExpGroups, SingletonGroupsGiveExactZeros) {
    const std::size_t n = 200;
    Fixture f = make_fixture(n, 7, 4, 5, 9U);
    for (std::size_t t = 0; t < n; ++t) {
        f.grp[t] = static_cast<std::uint32_t>(t);
    }
    GrpScratch sc;
    sc.prepare(n, n);
    std::vector<GrpBin> out(f.n_leaves * f.stride);
    miter::exp_groups::grp_sweep(f.col.data(), nullptr, n, true, f.leaf.data(), f.h.data(),
                                 f.grp.data(), f.n_leaves, f.stride, nullptr, 0U, f.stride - 1U, sc,
                                 out.data());
    for (const GrpBin& b : out) {
        EXPECT_EQ(b.dm, 0.0);
        EXPECT_EQ(b.x, 0.0);
        EXPECT_EQ(b.z, 0.0);
        EXPECT_EQ(b.ms, 0.0);
    }
    std::vector<float> g(n);
    for (std::size_t t = 0; t < n; ++t) {
        g[t] = static_cast<float>(t % 13) - 6.0F;
    }
    double lg[4] = {};
    double lh[4] = {};
    for (std::size_t t = 0; t < n; ++t) {
        lg[f.leaf[t]] += g[t];
        lh[f.leaf[t]] += f.h[t];
    }
    double lm[4] = {1.0, 1.0, 1.0, 1.0};
    EXPECT_EQ(miter::exp_groups::level_tau2(g.data(), f.h.data(), f.grp.data(), f.leaf.data(), n, 4,
                                            lg, lh, sc, lm),
              0.0);
    for (const double m : lm) {
        EXPECT_EQ(m, 0.0);
    }
}

TEST(ExpGroups, LevelTau2RecoversRandomInterceptVariance) {
    // g = b_k + e (unit hessian): tau2 = Var(b) = 0.6, Var(e) = 1.
    std::mt19937 rng(5U);
    std::normal_distribution<double> nd(0.0, 1.0);
    const std::uint32_t k = 400;
    const std::size_t m = 10;
    const std::size_t n = k * m;
    std::vector<float> g(n);
    std::vector<float> h(n, 1.0F);
    std::vector<std::uint32_t> grp(n);
    std::vector<std::uint8_t> leaf(n, 0U);
    for (std::uint32_t j = 0; j < k; ++j) {
        const double b = std::sqrt(0.6) * nd(rng);
        for (std::size_t i = 0; i < m; ++i) {
            grp[j * m + i] = j;
            g[j * m + i] = static_cast<float>(b + nd(rng));
        }
    }
    double lg = 0.0;
    for (const float v : g) {
        lg += v;
    }
    const double lh = static_cast<double>(n);
    GrpScratch sc;
    sc.prepare(k, n);
    double lm = 0.0;
    const double tau2 = miter::exp_groups::level_tau2(g.data(), h.data(), grp.data(), leaf.data(),
                                                      n, 1, &lg, &lh, sc, &lm);
    EXPECT_NEAR(lm, static_cast<double>(k) * static_cast<double>(m * (m - 1U)), 1e-6);
    EXPECT_NEAR(tau2, 0.6, 0.12);
    // One group: no between-group contrast is estimable within it, but the cross-products stay
    // defined (centred on the leaf mean, they sum to <= 0 here: tau2 = 0).
    std::vector<std::uint32_t> one(n, 0U);
    EXPECT_EQ(miter::exp_groups::level_tau2(g.data(), h.data(), one.data(), leaf.data(), n, 1, &lg,
                                            &lh, sc, &lm),
              0.0);
}

TEST(ExpGroups, StructuredPermutationIdentities) {
    const std::size_t n = 257;
    std::vector<std::uint32_t> plain;
    miter::build_structured_ctr_perm(n, 42U, 1U, nullptr, 0U, nullptr, plain);
    // Singleton groups (dense ids = row index): the plain row shuffle.
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = static_cast<std::uint32_t>(i);
    }
    std::vector<std::uint32_t> p;
    miter::build_structured_ctr_perm(n, 42U, 1U, ids.data(), static_cast<std::uint32_t>(n), nullptr,
                                     p);
    EXPECT_EQ(p, plain);
    // All-equal time: the plain shuffle (ties keep the random order).
    std::vector<std::uint32_t> t0(n, 0U);
    miter::build_structured_ctr_perm(n, 42U, 1U, nullptr, 0U, t0.data(), p);
    EXPECT_EQ(p, plain);
    // Distinct times: time order.
    std::vector<std::uint32_t> tr(n);
    for (std::size_t i = 0; i < n; ++i) {
        tr[i] = static_cast<std::uint32_t>(n - 1U - i);
    }
    miter::build_structured_ctr_perm(n, 42U, 1U, nullptr, 0U, tr.data(), p);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(p[i], n - 1U - i);
    }
    // Groups: each group's rows are contiguous; reproducible for a seed.
    std::vector<std::uint32_t> g5(n);
    for (std::size_t i = 0; i < n; ++i) {
        g5[i] = static_cast<std::uint32_t>(i % 5U);
    }
    miter::build_structured_ctr_perm(n, 42U, 0U, g5.data(), 5U, nullptr, p);
    std::set<std::uint32_t> closed;
    for (std::size_t i = 1; i < n; ++i) {
        if (g5[p[i]] != g5[p[i - 1U]]) {
            EXPECT_EQ(closed.count(g5[p[i]]), 0U);
            closed.insert(g5[p[i - 1U]]);
        }
    }
    std::vector<std::uint32_t> p2;
    miter::build_structured_ctr_perm(n, 42U, 0U, g5.data(), 5U, nullptr, p2);
    EXPECT_EQ(p, p2);
}

TEST(ExpGroups, OwnGroupExclusionIdentities) {
    const std::size_t n = 300;
    std::mt19937 rng(2U);
    std::vector<std::uint64_t> keys(n);
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) {
        keys[i] = rng() % 7U;
        y[i] = static_cast<double>(rng() % 2U);
    }
    std::vector<std::uint32_t> perm;
    miter::build_structured_ctr_perm(n, 1U, 0U, nullptr, 0U, nullptr, perm);
    const double prior = 0.5;
    miter::CtrScratch s1;
    miter::CtrScratch s2;
    miter::CtrScratch gs;
    s1.prepare(n);
    s2.prepare(n);
    gs.prepare(n);
    std::vector<float> a(n);
    std::vector<float> b(n);
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, perm, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), 1.0, s1,
                                                a.data());
    // Singleton groups: nothing to leave out, bit-identical.
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = static_cast<std::uint32_t>(i);
    }
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, perm, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), 1.0, s2,
                                                b.data(), ids.data(), &gs);
    EXPECT_EQ(a, b);
    // One group: every statistic is the prior.
    std::vector<std::uint32_t> one(n, 0U);
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, perm, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), 1.0, s2,
                                                b.data(), one.data(), &gs);
    for (const float v : b) {
        EXPECT_EQ(v, static_cast<float>(prior));
    }
    // Groups = keys: a row's key is only in its own group, so the statistic is the prior too.
    std::vector<std::uint32_t> gk(n);
    for (std::size_t i = 0; i < n; ++i) {
        gk[i] = static_cast<std::uint32_t>(keys[i]);
    }
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, perm, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), 1.0, s2,
                                                b.data(), gk.data(), &gs);
    for (const float v : b) {
        EXPECT_EQ(v, static_cast<float>(prior));
    }
}

TEST(ExpGroups, PerBinDerSimonianLairdEqualsPerLeafWithConstantV) {
    std::mt19937 rng(4U);
    const std::size_t nl = 3;
    const std::size_t nb = 8;
    std::vector<miter::HistBin> fh(nl * nb);
    for (auto& b : fh) {
        b.h = 1.0 + static_cast<double>(rng() % 50);
        b.g = (static_cast<double>(rng() % 200) - 100.0) / 10.0;
        b.c = static_cast<std::int32_t>(b.h);
    }
    const double v_leaf[3] = {1.3, 0.7, 2.1};
    std::vector<double> v_bin(nl * nb);
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            v_bin[l * nb + b] = v_leaf[l];
        }
    }
    double m1[3];
    double m2[3];
    const double t1 = miter::ebcat_tau2(fh.data(), nl, nb, nb, nullptr, 1.0, m1, v_leaf);
    const double t2 = miter::ebcat_tau2_vbin(fh.data(), nl, nb, nb, nullptr, v_bin.data(), m2);
    EXPECT_NEAR(t1, t2, 1e-12 * (1.0 + t1));
    for (std::size_t l = 0; l < nl; ++l) {
        EXPECT_NEAR(m1[l], m2[l], 1e-12);
    }
}

} // namespace
