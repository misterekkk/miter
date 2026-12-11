// MITER_EXP_BRD=deff: exp_deff's tight-X-cluster partition and excess design effect against the
// numpy reference notes/port_fix/ref/deff_ref.py (Gemini's detect_tight_x_clusters /
// estimate_excess_deff with direct-difference distances and stable index tie breaks), on data
// from integer formulas both sides evaluate exactly. MITER_EXP_BRD=catdf: cat_anova's
// effective-df main-effect test against notes/port_fix/ref/catdf_ref.py.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

#include "core/exp_cat.hpp"
#include "core/exp_deff.hpp"

namespace {

struct DeffCase {
    int kind;
    double m_bar;
    std::size_t n_g;
    double deff;
    std::vector<int> cid;
    std::vector<int> nn;
};

const DeffCase kDeff[] = {
    {1,
     3.4,
     13,
     1.5764024933214604,
     {0, 1, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 6,
      0, 1, 2, 3, 4, 5, 7, 6, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 6},
     {10, 2, 21, 2, 25, 24, 9, 8, 19, 7, 20, 20, 10, 2, 33, 16, 35, 16, 3, 8,
      10, 2, 21, 2, 25, 24, 9, 8, 19, 7, 20, 20, 10, 2, 33, 16, 35, 16, 3, 8}},
    {2,
     4.166666666666667,
     19,
     1.3386403977224703,
     {2,  10, 0, 0,  10, 2, 3, 1,  11, 12, 7,  13, 4, 5, 10, 16, 1,  8, 5, 5,
      14, 6,  7, 11, 13, 1, 0, 8,  17, 1,  12, 0,  4, 1, 6,  9,  6,  1, 4, 0,
      12, 1,  0, 8,  0,  6, 2, 11, 7,  9,  5,  3,  3, 8, 15, 4,  18, 3, 7, 2},
     {30, 31, 28, 28, 31, 30, 24, 48, 31, 6,  32, 30, 48, 17, 31, 3,  48, 36, 17, 17,
      27, 27, 32, 31, 0,  48, 44, 36, 39, 48, 51, 28, 48, 48, 27, 43, 27, 48, 48, 28,
      57, 48, 44, 50, 28, 27, 30, 31, 29, 43, 17, 24, 24, 13, 27, 48, 3,  24, 48, 30}},
    {3,
     2.466666666666667,
     13,
     1.0,
     {0, 1, 2,  3, 4, 12, 5, 6, 7,  8, 9, 10, 0, 1, 2,
      3, 4, 11, 5, 6, 7,  8, 9, 10, 0, 1, 2,  3, 4, 11},
     {28, 21, 17, 0, 24, 25, 3, 1, 17, 0,  4,  17, 28, 21, 17,
      0,  24, 11, 3, 1,  17, 0, 4, 17, 28, 21, 17, 0,  24, 11}},
};

struct Data {
    std::size_t n = 0;
    std::vector<std::vector<double>> cols;
    std::vector<std::vector<std::uint32_t>> cats;
};

Data make_case(int kind) {
    Data D;
    if (kind == 1) {
        D.n = 40;
        for (int c = 0; c < 3; ++c) {
            std::vector<double> x(D.n);
            for (int i = 0; i < 40; ++i) {
                const double base =
                    static_cast<double>(((i % 20) * 7919 + c * 104729) % 1000) / 100.0;
                x[i] = base + ((i >= 20) ? static_cast<double>((i * 31) % 7 - 3) * 1e-3 : 0.0);
            }
            D.cols.push_back(x);
        }
        std::vector<std::uint32_t> k(D.n);
        for (int i = 0; i < 40; ++i) {
            k[i] = static_cast<std::uint32_t>((i % 20) % 3);
        }
        D.cats.push_back(k);
    } else if (kind == 2) {
        D.n = 60;
        for (int c = 0; c < 4; ++c) {
            std::vector<double> x(D.n);
            for (int i = 0; i < 60; ++i) {
                x[i] = static_cast<double>((i * 7919 + c * 104729 + i * i * 31) % 1009) / 97.0;
            }
            D.cols.push_back(x);
        }
    } else {
        D.n = 30;
        for (int c = 0; c < 2; ++c) {
            std::vector<double> x(D.n);
            for (int i = 0; i < 30; ++i) {
                x[i] = static_cast<double>((i * 7 + c) % 3);
            }
            D.cols.push_back(x);
        }
        D.cols[1][5] = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::uint32_t> k(D.n);
        for (int i = 0; i < 30; ++i) {
            k[i] = static_cast<std::uint32_t>((i * 5) % 4);
        }
        D.cats.push_back(k);
    }
    return D;
}

miter::exp_deff::Partition partition_of(const Data& D) {
    const std::size_t pn = D.cols.size();
    const std::size_t pc = D.cats.size();
    std::vector<double> zrm(D.n * pn);
    for (std::size_t c = 0; c < pn; ++c) {
        const std::vector<double> z = miter::exp_deff::standardize(D.cols[c].data(), D.n);
        for (std::size_t i = 0; i < D.n; ++i) {
            zrm[i * pn + c] = z[i];
        }
    }
    std::vector<std::uint32_t> crm(D.n * pc);
    for (std::size_t c = 0; c < pc; ++c) {
        for (std::size_t i = 0; i < D.n; ++i) {
            crm[i * pc + c] = D.cats[c][i];
        }
    }
    return miter::exp_deff::build(D.n, pn, zrm, pc, crm);
}

std::vector<double> residuals(std::size_t n) {
    std::vector<double> z(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto ii = static_cast<int>(i);
        z[i] = static_cast<double>(((ii % 20) * 13) % 9 - 4) / 4.0 +
               static_cast<double>((ii * 17) % 11 - 5) / 10.0;
    }
    return z;
}

} // namespace

TEST(ExpDeff, PartitionAndDesignEffectMatchReference) {
    for (const DeffCase& k : kDeff) {
        const Data D = make_case(k.kind);
        const miter::exp_deff::Partition P = partition_of(D);
        ASSERT_EQ(P.n_g, k.n_g) << "case " << k.kind;
        EXPECT_NEAR(P.m_bar, k.m_bar, 1e-12);
        for (std::size_t i = 0; i < D.n; ++i) {
            EXPECT_EQ(P.cid[i], k.cid[i]) << "case " << k.kind << " row " << i;
            EXPECT_EQ(static_cast<int>(P.nn[i]), k.nn[i]) << "case " << k.kind << " row " << i;
        }
        const std::vector<double> z = residuals(D.n);
        EXPECT_NEAR(miter::exp_deff::excess_deff(P, D.n, 1U, z), k.deff, 1e-9 * k.deff)
            << "case " << k.kind;
        // All singletons: D_eff = 1.
        miter::exp_deff::Partition single = P;
        for (std::size_t i = 0; i < D.n; ++i) {
            single.cid[i] = static_cast<std::int32_t>(i);
        }
        single.n_g = D.n;
        EXPECT_EQ(miter::exp_deff::excess_deff(single, D.n, 1U, z), 1.0);
    }
}

TEST(ExpDeff, ShexClassCopiesGiveTheSameDesignEffect) {
    // Two identical class copies (clusters = (class, cluster)) give the one-copy D_eff.
    const Data D = make_case(1);
    const miter::exp_deff::Partition P = partition_of(D);
    const std::vector<double> z = residuals(D.n);
    std::vector<double> z2(z);
    z2.insert(z2.end(), z.begin(), z.end());
    EXPECT_NEAR(miter::exp_deff::excess_deff(P, D.n, 2U, z2),
                miter::exp_deff::excess_deff(P, D.n, 1U, z), 1e-12);
}

TEST(ExpCatDf, EffectiveDfMatchesReference) {
    const double hg0[6] = {3.0, -1.5, 0.25, 4.0, -6.0, 0.5};
    const double hh[6] = {4.0, 2.0, 1.0, 5.0, 3.0, 1.0};
    const std::int32_t hc[6] = {4, 2, 1, 5, 3, 1};
    const double hl[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double lp_eff[2] = {-10.598180083110675, 0.0};
    const double lp_def[2] = {-9.761205943035426, -0.23912870214146534};
    for (int cse = 0; cse < 2; ++cse) {
        double hg[6];
        double G = 0.0;
        double H = 0.0;
        for (int b = 0; b < 6; ++b) {
            hg[b] = hg0[b] * ((cse == 0) ? 1.0 : 0.3);
            G += hg[b];
            H += hh[b];
        }
        const double phi = 0.7;
        const double L = 0.0;
        const std::int32_t C = 16;
        miter::exp_cat::AnovaIn in;
        in.n_leaves = 1;
        in.nb = 6;
        in.hg = hg;
        in.hh = hh;
        in.hu = hh;
        in.hL = hl;
        in.hc = hc;
        in.leaf_g = &G;
        in.leaf_h = &H;
        in.leaf_u = &H;
        in.leaf_L = &L;
        in.leaf_c = &C;
        in.phi = &phi;
        in.R = 0.0;
        const auto d = miter::exp_cat::cat_anova(in);
        EXPECT_NEAR(d.lp, lp_def[cse], 1e-9 * std::fabs(lp_def[cse])) << cse;
        in.eff_df = true;
        const auto e = miter::exp_cat::cat_anova(in);
        if (lp_eff[cse] == 0.0) {
            EXPECT_EQ(e.lp, 0.0);
        } else {
            EXPECT_NEAR(e.lp, lp_eff[cse], 1e-9 * std::fabs(lp_eff[cse])) << cse;
        }
    }
}
