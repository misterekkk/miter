// MITER_EXP_KEYED (R6 keyed lever 2, src/core/exp_keyed.hpp): the scalar projected null. Checked:
// the Politis-White block length matches the prototype (proto/r4/exp_c_lever2_wy.py
// politis_white_L), every draw keeps each parent's gradient total (leaf-sum conservation), rows of
// one group share a sign, the support rule and the env parsing.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

#include "core/exp_keyed.hpp"

namespace {

using miter::exp_keyed::KeyKind;
using miter::exp_keyed::ProjectedNull;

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

TEST(ExpKeyed, EnvParsing) {
    set_env("MITER_EXP_KEYED", "time");
    EXPECT_EQ(miter::exp_keyed::keyed_from_env(), KeyKind::kTime);
    set_env("MITER_EXP_KEYED", "zz");
    EXPECT_THROW((void)miter::exp_keyed::keyed_from_env(), std::invalid_argument);
    set_env("MITER_EXP_KEYED", nullptr);
    EXPECT_EQ(miter::exp_keyed::keyed_from_env(), KeyKind::kOff);
}

} // namespace
