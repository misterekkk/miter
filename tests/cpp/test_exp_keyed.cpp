// MITER_EXP_KEYED (R6 keyed lever 2, src/core/exp_keyed.hpp): the scalar projected null. Checked:
// the Politis-White block length matches the prototype (proto/r4/exp_c_lever2_wy.py
// politis_white_L), every draw keeps each parent's gradient total (leaf-sum conservation), rows of
// one group share a sign, the support rule and the env parsing (MITER_EXP_KEYED = auto | iid, the
// keyed null's ablation).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

#include "core/ctr.hpp"
#include "core/exp_keyed.hpp"

namespace {

using miter::exp_keyed::KeyKind;
using miter::exp_keyed::ProjectedNull;

std::vector<double> ar(std::size_t T, double phi) {
    std::vector<double> x(T, 0.0);
    for (std::size_t t = 1; t < T; ++t) {
        const double td = static_cast<double>(t);
        x[t] = phi * x[t - 1] + std::sin(1.3 * td * td + 0.7);
    }
    return x;
}

TEST(ExpKeyed, BlockLengthMatchesPrototype) {
    // Reference values: notes/port_v4 (politis_white_L on the same series, NumPy).
    EXPECT_EQ(miter::exp_keyed::pw_block_length(ar(200, 0.9)), 10U);
    EXPECT_EQ(miter::exp_keyed::pw_block_length(ar(500, 0.7)), 14U);
    EXPECT_EQ(miter::exp_keyed::pw_block_length(ar(100, 0.0)), 3U);
    EXPECT_EQ(miter::exp_keyed::pw_block_length(ar(60, 0.95)), 6U);
    EXPECT_EQ(miter::exp_keyed::pw_block_length(ar(11, 0.9)), 1U);
    std::vector<double> s(300);
    for (std::size_t t = 0; t < s.size(); ++t) {
        const double td = static_cast<double>(t);
        s[t] = std::sin(0.3 * td) + 0.5 * std::cos(1.7 * td);
    }
    EXPECT_EQ(miter::exp_keyed::pw_block_length(s), 30U);
    EXPECT_EQ(miter::exp_keyed::pw_block_length(std::vector<double>(50, 2.0)), 1U);
}

struct Fixture {
    std::vector<double> g, h;
    std::vector<std::uint32_t> leaf, unit;
};

Fixture make(std::size_t n, std::size_t units, std::size_t leaves) {
    Fixture f;
    std::uint64_t s = 7U;
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const double u = static_cast<double>(s >> 11U) * 0x1.0p-53;
        f.g.push_back(u - 0.4 + 0.1 * static_cast<double>(i % 3));
        f.h.push_back(0.1 + 0.2 * u);
        f.leaf.push_back(static_cast<std::uint32_t>((i * 7U) % leaves));
        f.unit.push_back(static_cast<std::uint32_t>((i * units) / n));
    }
    return f;
}

void check_conservation(KeyKind kind, std::size_t units) {
    const std::size_t L = 4;
    const Fixture f = make(240, units, L);
    const ProjectedNull pn(kind, f.unit, units, f.g, f.h, f.leaf, L);
    std::vector<double> G(L, 0.0);
    double abs_g = 0.0;
    for (std::size_t i = 0; i < f.g.size(); ++i) {
        G[f.leaf[i]] += f.g[i];
        abs_g += std::abs(f.g[i]);
    }
    std::uint64_t st = 42U;
    std::vector<double> gp, q;
    bool changed = false;
    for (int d = 0; d < 20; ++d) {
        pn.draw(st, gp, q);
        std::vector<double> Gp(L, 0.0);
        for (std::size_t i = 0; i < gp.size(); ++i) {
            Gp[f.leaf[i]] += gp[i];
            changed = changed || std::abs(gp[i] - f.g[i]) > 1e-9;
            ASSERT_GE(q[i], 0.0);
        }
        for (std::size_t l = 0; l < L; ++l) {
            EXPECT_LE(std::abs(Gp[l] - G[l]), 1e-12 * abs_g);
        }
        EXPECT_TRUE(pn.conserves(gp));
    }
    EXPECT_TRUE(changed);
}

TEST(ExpKeyed, GroupDrawConservesLeafTotals) {
    check_conservation(KeyKind::kGroup, 12);
}

TEST(ExpKeyed, TimeDrawConservesLeafTotals) {
    check_conservation(KeyKind::kTime, 40);
}

TEST(ExpKeyed, GroupSharesSign) {
    // With one leaf of constant h, gp - (mean shift) is sign_u * r_i: rows of a group flip
    // together.
    Fixture f = make(120, 6, 1);
    for (double& v : f.h) {
        v = 1.0;
    }
    const ProjectedNull pn(KeyKind::kGroup, f.unit, 6, f.g, f.h, f.leaf, 1);
    std::uint64_t st = 3U;
    std::vector<double> gp, q;
    pn.draw(st, gp, q);
    // One leaf, h = 1: gp_i = z_i + c with one common c and z_i = s_u r_i.
    const std::vector<double>& r = pn.residual();
    for (std::size_t u = 0; u < 6; ++u) {
        std::vector<std::size_t> rows;
        for (std::size_t i = 0; i < gp.size(); ++i) {
            if (f.unit[i] == u) {
                rows.push_back(i);
            }
        }
        // (gp_a - gp_b) = s_u (r_a - r_b) for rows a, b of one group.
        const std::size_t a = rows[0];
        const std::size_t b = rows[1];
        const double ratio = (gp[a] - gp[b]) / (r[a] - r[b]);
        EXPECT_NEAR(std::abs(ratio), 1.0, 1e-12);
        for (std::size_t k = 2; k < rows.size(); ++k) {
            EXPECT_NEAR((gp[rows[k]] - gp[a]) / (r[rows[k]] - r[a]), ratio, 1e-9);
        }
    }
}

TEST(ExpKeyed, SupportRuleAndValidation) {
    EXPECT_FALSE(miter::exp_keyed::keyed_active(KeyKind::kGroup, 3, 100));
    EXPECT_FALSE(miter::exp_keyed::keyed_active(KeyKind::kGroup, 100, 100)); // all singletons
    EXPECT_TRUE(miter::exp_keyed::keyed_active(KeyKind::kGroup, 4, 100));
    EXPECT_FALSE(miter::exp_keyed::keyed_active(KeyKind::kTime, 11, 100));
    EXPECT_TRUE(miter::exp_keyed::keyed_active(KeyKind::kTime, 12, 100));
    std::size_t U = 0;
    const auto inv = miter::exp_keyed::dense_ids({3.0, 1.0, 3.0, 2.0}, U);
    EXPECT_EQ(U, 3U);
    EXPECT_EQ(inv, (std::vector<std::uint32_t>{2U, 0U, 2U, 1U}));
    EXPECT_THROW((void)miter::exp_keyed::dense_ids({1.0, std::nan("")}, U), std::invalid_argument);
    const Fixture f = make(20, 4, 2);
    std::vector<double> hz(f.h);
    for (std::size_t i = 0; i < hz.size(); ++i) {
        if (f.leaf[i] == 1U) {
            hz[i] = 0.0;
        }
    }
    EXPECT_THROW(ProjectedNull(KeyKind::kGroup, f.unit, 4, f.g, hz, f.leaf, 2),
                 std::invalid_argument);
}

void put_env(const char* key, const char* value) {
#ifdef _WIN32
    (void)_putenv_s(key, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        ::unsetenv(key);
    } else {
        ::setenv(key, value, 1);
    }
#endif
}

TEST(ExpKeyed, EnvParsing) {
    using miter::exp_keyed::NullMode;
    put_env("MITER_EXP_KEYED", "iid");
    EXPECT_EQ(miter::exp_keyed::null_mode_from_env(), NullMode::kIid);
    put_env("MITER_EXP_KEYED", "time"); // the pre-wiring token: keys now come from fit()
    EXPECT_THROW((void)miter::exp_keyed::null_mode_from_env(), std::invalid_argument);
    put_env("MITER_EXP_KEYED", "auto");
    EXPECT_EQ(miter::exp_keyed::null_mode_from_env(), NullMode::kAuto);
    put_env("MITER_EXP_KEYED", nullptr);
    EXPECT_EQ(miter::exp_keyed::null_mode_from_env(), NullMode::kAuto);
}

// fit(groups=, time=) CTR permutations (M2 / M4, ported from exp/gtkey 806670a).
TEST(KeyedCtr, StructuredPermutationIdentities) {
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

// No leakage across groups in the ordered target statistics: a row's CTR is the prior-smoothed
// mean of the EARLIER rows with its key that are NOT of its group (brute force), for random keys
// and groups; singleton groups are bit-identical to no groups; one group gives the prior.
TEST(KeyedCtr, OwnGroupLeaveOut) {
    const std::size_t n = 300;
    std::mt19937 rng(2U);
    std::vector<std::uint64_t> keys(n);
    std::vector<double> y(n);
    std::vector<std::uint32_t> grp(n);
    for (std::size_t i = 0; i < n; ++i) {
        keys[i] = rng() % 7U;
        y[i] = static_cast<double>(rng() % 2U);
        grp[i] = static_cast<std::uint32_t>(rng() % 23U);
    }
    std::vector<std::uint32_t> perm;
    miter::build_structured_ctr_perm(n, 1U, 0U, grp.data(), 23U, nullptr, perm);
    const double prior = 0.5;
    const double pw = 1.0;
    miter::CtrScratch s1;
    miter::CtrScratch gs;
    s1.prepare(n);
    gs.prepare(n);
    std::vector<float> b(n);
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, perm, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), pw, s1,
                                                b.data(), grp.data(), &gs);
    for (std::size_t pos = 0; pos < n; ++pos) {
        const std::size_t i = perm[pos];
        double sw = 0.0;
        double swy = 0.0;
        for (std::size_t q = 0; q < pos; ++q) {
            const std::size_t j = perm[q];
            if (keys[j] == keys[i] && grp[j] != grp[i]) {
                sw += 1.0;
                swy += y[j];
            }
        }
        EXPECT_NEAR(b[i], (swy + pw * prior) / (sw + pw), 1e-6) << "row " << i;
    }
    // Singleton groups: nothing to leave out, bit-identical to no groups.
    std::vector<std::uint32_t> plain;
    miter::build_structured_ctr_perm(n, 1U, 0U, nullptr, 0U, nullptr, plain);
    std::vector<float> a(n);
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, plain, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), pw, s1,
                                                a.data());
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) {
        ids[i] = static_cast<std::uint32_t>(i);
    }
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, plain, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), pw, s1,
                                                b.data(), ids.data(), &gs);
    EXPECT_EQ(a, b);
    // One group: every statistic is the prior.
    std::vector<std::uint32_t> one(n, 0U);
    (void)miter::compute_online_ctr_multi_prior(keys.data(), n, plain, y.data(), nullptr,
                                                std::span<const double>(&prior, 1U), pw, s1,
                                                b.data(), one.data(), &gs);
    for (const float v : b) {
        EXPECT_EQ(v, static_cast<float>(prior));
    }
}

} // namespace
