// MITER_EXP_MCR6 (R6 multiclass engine MC_R6_damp, src/core/exp_mcr6.hpp): the pure parts.
// Reference numbers from the prototype (notes/port_v4/mc_parity/ref_unit.py: proto/r5/mc_r5.py
// pool_tau_nonneg, solve_map_coupled_r5 with F7, helmert; r6/sketch.py's BLAKE2b key). Checked
// also: env parsing, the dense linear algebra, the sketches' orthonormal bases, the split basis
// (orthonormal, sum-to-zero columns, C within the cap) and the damping update.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "core/exp_mcr6.hpp"

namespace {

namespace m6 = miter::exp_mcr6;

void expect_near(const std::vector<double>& a, const std::vector<double>& b, double tol) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(a[i], b[i], tol) << "at " << i;
    }
}

/// Column-major n x d basis: U^T U = I.
void expect_orthonormal(const std::vector<double>& U, std::size_t n, std::size_t d, double tol) {
    for (std::size_t a = 0; a < d; ++a) {
        for (std::size_t b = 0; b < d; ++b) {
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                s += U[a * n + i] * U[b * n + i];
            }
            EXPECT_NEAR(s, a == b ? 1.0 : 0.0, tol);
        }
    }
}

TEST(ExpMcr6, ParseConfig) {
    EXPECT_FALSE(m6::parse_config(nullptr).on);
    EXPECT_FALSE(m6::parse_config("0").on);
    const m6::Config a = m6::parse_config("all");
    EXPECT_TRUE(a.on && a.fisher && a.f3 && a.b3 && a.ipi && a.freeze && a.xmp && a.damp && a.b6);
    const m6::Config o = m6::parse_config("on");
    EXPECT_TRUE(o.on);
    EXPECT_FALSE(o.fisher || o.f3 || o.b3 || o.ipi || o.freeze || o.xmp || o.damp || o.b6);
    const m6::Config f = m6::parse_config("fisher,ipi");
    EXPECT_TRUE(f.fisher && f.ipi);
    EXPECT_FALSE(f.f3 || f.damp);
    EXPECT_THROW(m6::parse_config("fisher,bogus"), std::invalid_argument);
    EXPECT_THROW(m6::parse_config("b6"), std::invalid_argument);
    EXPECT_NO_THROW(m6::parse_config("damp,b6"));
}

TEST(ExpMcr6, HelmertMatchesPrototype) {
    expect_near(m6::helmert(4),
                {0.7071067811865475, 0.4082482904638631, 0.2886751345948129, -0.7071067811865475,
                 0.4082482904638631, 0.2886751345948129, 0.0, -0.8164965809277261,
                 0.2886751345948129, 0.0, 0.0, -0.8660254037844387},
                1e-15);
}

TEST(ExpMcr6, Blake2bKeyMatchesPython) {
    const double z[4] = {0.5, -1.25, 3.0, 1e-3};
    EXPECT_EQ(m6::hash_doubles(z, 4U), 7056443492278146743ULL);
}

TEST(ExpMcr6, PoolTauMatchesPrototype) {
    const std::vector<double> tau =
        m6::pool_tau({0.8, 60.0, -0.3, 1.1, 9.0}, {40.0, 60.0, 30.0, 0.0, 20.0},
                     {30.0, 50.0, 20.0, 1.0, 25.0}, {1.0, 1.5, 0.7, 1.0, 0.9}, true);
    expect_near(tau,
                {0.17202749140893475, 0.633866876585323, 0.09576226101413132, 0.4633333333333333,
                 0.4594208868427429},
                1e-12);
}

TEST(ExpMcr6, CoupledMapMatchesPrototype) {
    const std::vector<double> F = {
        0.0012301533574825742, 0.2987455375084699,   -0.2741378553622176,  -0.8905918387572742,
        -0.45467078517172255,  -0.9916465549964624,  0.060143602597438485, 1.3402152455545335,
        -0.49220651855132963,  -0.6204748998199404,  0.4898420501851982,   0.35688700816006075,
        0.10541424899789856,   -0.9304680447082047,  -0.02925182246327349, 0.6953031944582878,
        -1.344214547285082,    -0.45761576104021817, -1.901222739800844,   -1.289537739784976,
        -1.8417350377917323,   -0.23509113107468127, -1.2674464814437032,  0.2712643588217015,
        0.15675108662422516,   -0.18693094462995438, -2.516759710820513,   -0.5386928958466366,
        -0.048500945401071985, 0.11330898600330756,  -1.5301357655053935,  -0.47775327603393064,
        -0.9785190780566395,   -0.8088372394255993,  1.0608986233860787,   -0.8075346753318965};
    const std::vector<double> Q = {
        0.34088096683849883, 0.22777607125747468,  -0.5782015551270316, 0.44373529369911036,
        0.22777607125747468, 0.45684886625783017,  -0.2976847480682105, -0.2905182587273365,
        -0.5782015551270316, -0.2976847480682105,  1.497852520336762,   -1.0363937903034202,
        0.44373529369911047, -0.29051825872733644, -1.0363937903034202, 1.9297453094330521};
    const std::vector<std::uint32_t> y = {0, 1, 1, 2, 3, 0, 1, 2, 1};
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<double> m = {0.1, -0.2, 0.05, 0.0};
    const std::vector<double> B = m6::helmert(4);
    const std::vector<double> Pp = {2.0, 1.5, inf, 3.0};
    expect_near(m6::solve_map_coupled(9U, 4U, F.data(), y.data(), Pp.data(), m.data(), Q.data(), B),
                {0.004905031493767434, 0.22834248979026456, 0.0625, -0.295747521284032}, 1e-9);
    const std::vector<double> Pp2 = {2.0, inf, inf, 3.0};
    expect_near(
        m6::solve_map_coupled(9U, 4U, F.data(), y.data(), Pp2.data(), m.data(), Q.data(), B),
        {0.28094331482873264, -0.1875, 0.06250000000000001, -0.15594331482873264}, 1e-9);
}

TEST(ExpMcr6, EighAndQr) {
    const std::size_t n = 5U;
    std::mt19937_64 g(3);
    std::normal_distribution<double> nd;
    std::vector<double> M(n * n);
    for (double& v : M) {
        v = nd(g);
    }
    std::vector<double> A(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < n; ++k) {
                A[i * n + j] += M[i * n + k] * M[j * n + k];
            }
        }
    }
    std::vector<double> w;
    std::vector<double> V;
    m6::eigh(n, A, w, V);
    for (std::size_t j = 0; j < n; ++j) {
        if (j > 0U) {
            EXPECT_LE(w[j - 1U], w[j]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            double av = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                av += A[i * n + k] * V[k * n + j];
            }
            EXPECT_NEAR(av, w[j] * V[i * n + j], 1e-9);
        }
    }
    // qr_q of a 6 x 3 matrix (row-major): orthonormal columns spanning M's columns.
    std::vector<double> X(18);
    for (double& v : X) {
        v = nd(g);
    }
    const std::vector<double> Qm = m6::qr_q(6U, 3U, X);
    for (std::size_t a = 0; a < 3U; ++a) {
        for (std::size_t b = 0; b < 3U; ++b) {
            double s = 0.0;
            for (std::size_t i = 0; i < 6U; ++i) {
                s += Qm[i * 3U + a] * Qm[i * 3U + b];
            }
            EXPECT_NEAR(s, a == b ? 1.0 : 0.0, 1e-12);
        }
    }
}

TEST(ExpMcr6, SketchesAreOrthonormal) {
    const std::size_t n = 300U;
    std::mt19937_64 g(5);
    std::normal_distribution<double> nd;
    std::vector<std::vector<double>> num(90U, std::vector<double>(n));
    for (auto& c : num) {
        for (double& v : c) {
            v = nd(g);
        }
    }
    std::vector<std::vector<std::int32_t>> cat(1U, std::vector<std::int32_t>(n));
    for (std::size_t i = 0; i < n; ++i) {
        cat[0][i] = static_cast<std::int32_t>(i % 7U);
    }
    const auto cols = m6::sketch_columns(n, num, cat);
    EXPECT_EQ(cols.size(), 90U * 2U + 7U);
    std::size_t d3 = 0U;
    const std::vector<double> U3 = m6::sketch_f3(n, cols, d3);
    EXPECT_GE(d3, 32U);
    EXPECT_LE(d3, 129U);
    expect_orthonormal(U3, n, d3, 1e-9);
    std::size_t d5 = 0U;
    const std::vector<double> U5 = m6::sketch_r5(n, cols, d5);
    EXPECT_LE(d5, 64U);
    expect_orthonormal(U5, n, d5, 1e-9);
}

TEST(ExpMcr6, SplitBasisOrthonormalSumZero) {
    const std::size_t n = 400U;
    const std::size_t K = 9U;
    std::mt19937_64 g(11);
    std::normal_distribution<double> nd;
    std::vector<std::vector<double>> num(4U, std::vector<double>(n));
    for (auto& c : num) {
        for (double& v : c) {
            v = nd(g);
        }
    }
    std::vector<double> P(K * n);
    std::vector<double> Y(K * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            P[k * n + i] = std::exp(0.5 * nd(g) + 0.3 * num[k % 4U][i]);
            s += P[k * n + i];
        }
        for (std::size_t k = 0; k < K; ++k) {
            P[k * n + i] /= s;
        }
        Y[(i % K) * n + i] = 1.0;
    }
    const auto cols = m6::sketch_columns(n, num, {});
    std::size_t dx = 0U;
    const std::vector<double> Ux = m6::sketch_f3(n, cols, dx);
    const std::vector<double> B = m6::helmert(K);
    for (std::size_t round = 0; round < 3U; ++round) {
        for (int b3 = 0; b3 < 2; ++b3) {
            m6::BasisInfo info;
            std::mt19937_64 gr(round);
            const std::vector<double> V = m6::sample_basis(
                n, K, P.data(), Y.data(), Ux.data(), dx, B, round, b3 != 0, true,
                [&]() { return nd(gr); }, info, 4U);
            const std::size_t C = info.C;
            ASSERT_GE(C, 1U);
            ASSERT_LE(C, 4U);
            ASSERT_EQ(V.size(), K * C);
            for (std::size_t a = 0; a < C; ++a) {
                double cs = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    cs += V[k * C + a];
                }
                EXPECT_NEAR(cs, 0.0, 1e-10);
                for (std::size_t b = 0; b < C; ++b) {
                    double s = 0.0;
                    for (std::size_t k = 0; k < K; ++k) {
                        s += V[k * C + a] * V[k * C + b];
                    }
                    EXPECT_NEAR(s, a == b ? 1.0 : 0.0, 1e-10);
                }
            }
        }
    }
}

TEST(ExpMcr6, DampUpdate) {
    EXPECT_DOUBLE_EQ(m6::damp_update(0.0, 1.0, 1.2, true), 0.0);  // no overshoot: target 0
    EXPECT_DOUBLE_EQ(m6::damp_update(0.0, 1.0, 0.5, false), 0.3); // rho .5: target 1
    EXPECT_DOUBLE_EQ(m6::damp_update(1.0, 1.0, 0.1, false), 0.7 + 0.3 * 3.0); // floor .25
    EXPECT_DOUBLE_EQ(m6::damp_update(1.0, 0.0, 0.0, false), 1.0);             // no gain: unchanged
    EXPECT_DOUBLE_EQ(m6::damp_update(1.0, 0.0, 0.0, true), 0.7);              // b6: decays
    EXPECT_DOUBLE_EQ(m6::round_even(2.5), 2.0);
    EXPECT_DOUBLE_EQ(m6::round_even(3.5), 4.0);
}

// #58 (V4 triage): sample weights are frequency weights. Integer weights give the statistics of the
// rows repeated w times: phi, the class components, the leaf MAP, the tree's leaves, the damping
// probe and the sketch median.
TEST(ExpMcr6, IntegerWeightsAreRowCopies) {
    const std::size_t n = 40U;
    const std::size_t K = 4U;
    std::mt19937_64 rng(7U);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> F(K * n);
    std::vector<double> P(K * n);
    std::vector<double> y(n);
    std::vector<double> w(n);
    std::vector<std::uint32_t> path(n);
    for (std::size_t i = 0; i < n; ++i) {
        double se = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            F[k * n + i] = 0.7 * nd(rng);
            se += std::exp(F[k * n + i]);
        }
        for (std::size_t k = 0; k < K; ++k) {
            P[k * n + i] = std::exp(F[k * n + i]) / se;
        }
        y[i] = static_cast<double>(rng() % K);
        w[i] = static_cast<double>(1U + rng() % 3U);
        path[i] = static_cast<std::uint32_t>(rng() % 4U);
    }
    // The duplicated data, class-major.
    std::vector<std::size_t> src;
    for (std::size_t i = 0; i < n; ++i) {
        for (int c = 0; c < static_cast<int>(w[i]); ++c) {
            src.push_back(i);
        }
    }
    const std::size_t nd_ = src.size();
    std::vector<double> Fd(K * nd_);
    std::vector<double> Pd(K * nd_);
    std::vector<double> yd(nd_);
    std::vector<std::uint32_t> pathd(nd_);
    for (std::size_t j = 0; j < nd_; ++j) {
        for (std::size_t k = 0; k < K; ++k) {
            Fd[k * nd_ + j] = F[k * n + src[j]];
            Pd[k * nd_ + j] = P[k * n + src[j]];
        }
        yd[j] = y[src[j]];
        pathd[j] = path[src[j]];
    }
    m6::ClassFrame cw;
    cw.build(n, K, P.data(), y.data(), w.data());
    m6::ClassFrame cd;
    cd.build(nd_, K, Pd.data(), yd.data());
    expect_near(m6::hier_class_phi(cw, path.data(), 4U), m6::hier_class_phi(cd, pathd.data(), 4U),
                1e-10);
    for (std::size_t k = 0; k < K; ++k) {
        EXPECT_NEAR(m6::eb_var_phi_d(n, cw.G.data() + k * n, cw.H.data() + k * n,
                                     cw.U.data() + k * n, path.data(), 4U, w.data()),
                    m6::eb_var_phi_d(nd_, cd.G.data() + k * nd_, cd.H.data() + k * nd_,
                                     cd.U.data() + k * nd_, pathd.data(), 4U),
                    1e-10);
    }
    std::vector<std::uint32_t> lid(n);
    std::vector<std::uint8_t> gor(n);
    std::vector<std::uint32_t> lidd(nd_);
    std::vector<std::uint8_t> gord(nd_);
    for (std::size_t i = 0; i < n; ++i) {
        lid[i] = path[i] >> 1U;
        gor[i] = static_cast<std::uint8_t>(path[i] & 1U);
    }
    for (std::size_t j = 0; j < nd_; ++j) {
        lidd[j] = lid[src[j]];
        gord[j] = gor[src[j]];
    }
    for (const bool sw : {false, true}) {
        const m6::ClassComp a = m6::raw_class_components(cw, lid.data(), gor.data(), 2U, sw, true);
        const m6::ClassComp b =
            m6::raw_class_components(cd, lidd.data(), gord.data(), 2U, sw, true);
        expect_near(a.e_m, b.e_m, 1e-9);
        expect_near(a.W_m, b.W_m, 1e-9);
        expect_near(a.df_m, b.df_m, 1e-9);
        expect_near(a.nu_u, b.nu_u, 1e-9);
        expect_near(a.e_i, b.e_i, 1e-9);
    }
    const std::vector<double> B = m6::helmert(K);
    std::vector<double> pi(K, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        pi[static_cast<std::size_t>(y[i])] += w[i];
    }
    for (double& v : pi) {
        v = (v + 0.5) / (static_cast<double>(nd_) + 0.5 * static_cast<double>(K));
    }
    m6::Config cfg = m6::parse_config("all");
    for (const double kappa : {0.0, 0.4}) {
        m6::LeafInput li;
        li.K = K;
        li.keep = 2U;
        li.q = {0.9, 0.7};
        li.sandwich = {0, 1};
        li.V = B.data(); // C = K - 1: no complement check
        li.C = K - 1U;
        li.B = &B;
        li.pi = &pi;
        li.kappa = kappa;
        m6::LeafInput lw = li;
        lw.n = n;
        lw.P = P.data();
        lw.y = y.data();
        lw.F = F.data();
        lw.path = path.data();
        lw.w = w.data();
        m6::LeafInput ld = li;
        ld.n = nd_;
        ld.P = Pd.data();
        ld.y = yd.data();
        ld.F = Fd.data();
        ld.path = pathd.data();
        std::vector<double> qa;
        std::vector<double> qb;
        const std::vector<double> ra = m6::tree_leaves(lw, cfg, qa);
        const std::vector<double> rb = m6::tree_leaves(ld, cfg, qb);
        expect_near(ra, rb, 1e-8);
        double Da = 0.0;
        double ea = 0.0;
        double Db = 0.0;
        double eb = 0.0;
        m6::damp_probe(n, K, P.data(), y.data(), F.data(), path.data(), ra, Da, ea, w.data());
        m6::damp_probe(nd_, K, Pd.data(), yd.data(), Fd.data(), pathd.data(), ra, Db, eb);
        EXPECT_NEAR(Da, Db, 1e-9);
        EXPECT_NEAR(ea, eb, 1e-9);
    }
    std::vector<double> x(n);
    std::vector<double> xd(nd_);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = nd(rng);
    }
    for (std::size_t j = 0; j < nd_; ++j) {
        xd[j] = x[src[j]];
    }
    std::vector<double> srt(xd);
    std::sort(srt.begin(), srt.end());
    const double med =
        (nd_ % 2U == 1U) ? srt[nd_ / 2U] : 0.5 * (srt[nd_ / 2U - 1U] + srt[nd_ / 2U]);
    EXPECT_DOUBLE_EQ(m6::weighted_median(x, w.data()), med);
}

} // namespace
