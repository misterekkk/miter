// brd-speed (notes/brd_speed/fix): the UGAIN scorer's shortcuts (skip empty bins, A = B when the
// NaN bin is empty, one sec_h per side) give bit for bit the plain per-bin evaluation, and the
// obledge edge sample keeps every ceil(nv / kEdgeSample)-th value.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <vector>

#include "core/exp_noise.hpp"
#include "core/exp_obl.hpp"
#include "core/symmetric_internal.hpp"

namespace {

using miter::HistBin;
using miter::sym_detail::UgNoise;

// The scorer as of 9f6ce6c (every bin evaluated, A always evaluated, sec_h inside ug_child_q and
// ug_den separately): the reference. 9f6ce6c wrote put(eval_state(..., term), term, ...): the
// order in which a call's arguments are evaluated is unspecified, so `term` was copied before
// eval_state set it where the compiler goes right to left (GCC on x86-64, MSVC: the previous bin's
// term was added), after it with Clang (macOS: the current term). The reference evaluates the
// state first, the Clang order: the one every NEW / NEW2 result so far was computed with (macOS).
void ugain_ref(const HistBin* hp, const HistBin* qp, std::size_t T, bool check_nan,
               std::size_t nan_bin, double lg, double lh, std::int32_t lc, double lq, double ps,
               double lam, double min_h, std::int32_t min_c, double* totB, std::uint8_t* badB,
               std::uint8_t* anyB, double* totA, std::uint8_t* badA, std::uint8_t* anyA,
               const UgNoise* pq, std::size_t leaf) {
    using namespace miter::sym_detail;
    const double sh_r = (pq != nullptr) ? pq->sh_r : 0.0;
    const double sh_hc = (pq != nullptr) ? pq->sh_hcap : 0.0;
    if (lc <= 1) {
        return;
    }
    const double hz = 1e-12 * lh;
    const HistBin nb = check_nan ? hp[nan_bin] : HistBin{};
    const double nq = check_nan ? qp[nan_bin].g : 0.0;
    auto eval_state = [&](double gv, double hv, std::int32_t cv, double qv,
                          double& term_out) -> std::uint8_t {
        const std::int32_t cr = lc - cv;
        if (cv <= 0 || cr <= 0) {
            return 0U;
        }
        if (cv < min_c || cr < min_c) {
            return 2U;
        }
        const double hr = lh - hv;
        if (hv < min_h || hr < min_h) {
            return (hv <= 0.0 || hr <= hz) ? 0U : 2U;
        }
        if (sym_unregularized_empty_side(hv, hr, hz, lam, min_h)) {
            return 0U;
        }
        const double gr = lg - gv;
        const double qv2 = ug_child_q(pq, leaf, gv, hv, cv, qv);
        const double qr = ug_child_q(pq, leaf, gr, hr, cr, lq - qv);
        term_out = (gv * gv - qv2) / ug_den(gv, hv, lam, sh_r, static_cast<double>(cv) * sh_hc) +
                   (gr * gr - qr) / ug_den(gr, hr, lam, sh_r, static_cast<double>(cr) * sh_hc) - ps;
        return 1U;
    };
    auto put = [](std::uint8_t st, double term, double* tot, std::uint8_t* bad, std::uint8_t* any,
                  std::size_t b) {
        if (st == 1U) {
            tot[b] += term;
            any[b] = 1U;
        } else if (st == 2U) {
            bad[b] = 1U;
        }
    };
    double g = 0.0;
    double h = 0.0;
    double q = 0.0;
    std::int32_t c = 0;
    double term = 0.0;
    for (std::size_t b = 0U; b < T; ++b) {
        g += hp[b].g;
        h += hp[b].h;
        c += hp[b].c;
        q += qp[b].g;
        if (lc - c <= 0) {
            return;
        }
        std::uint8_t st = eval_state(g, h, c, q, term);
        put(st, term, totB, badB, anyB, b);
        if (check_nan) {
            st = eval_state(g + nb.g, h + nb.h, c + nb.c, q + nq, term);
            put(st, term, totA, badA, anyA, b);
        }
    }
    if (check_nan) {
        g += hp[T].g;
        h += hp[T].h;
        c += hp[T].c;
        q += qp[T].g;
        if (lc - c <= 0) {
            return;
        }
        const std::uint8_t st = eval_state(g, h, c, q, term);
        put(st, term, totB, badB, anyB, T);
    }
}

struct Out {
    std::vector<double> totB, totA;
    std::vector<std::uint8_t> badB, anyB, badA, anyA;
    explicit Out(std::size_t n)
        : totB(n, 0.0), totA(n, 0.0), badB(n, 0), anyB(n, 0), badA(n, 0), anyA(n, 0) {}
};

TEST(BrdSpeed, UgainScorerBitIdenticalToPlainEvaluation) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const double phi[4] = {0.8, 1.7, 0.05, 3.0};
    const double mu[4] = {0.1, -0.4, 0.0, 2.0};
    int n_cases = 0;
    for (int rep = 0; rep < 400; ++rep) {
        const std::size_t T = 1U + rng() % 70U;
        const bool check_nan = (rep % 3) != 0;
        const std::size_t nb = T + 1U + (check_nan ? 1U : 0U); // cells; NaN cell T + 1
        const double p_empty = U(rng);                         // up to all-empty histograms
        const bool nan_empty = (rep % 2) == 0;
        std::vector<HistBin> hp(nb);
        std::vector<HistBin> qp(nb);
        for (std::size_t b = 0; b < nb; ++b) {
            const bool nan_cell = check_nan && b == T + 1U;
            if (U(rng) < p_empty || (nan_cell && nan_empty)) {
                continue;
            }
            const int c = 1 + static_cast<int>(rng() % 6U);
            double g = 0.0, h = 0.0, q = 0.0;
            for (int r = 0; r < c; ++r) {
                const double gi = U(rng) * 2.0 - 1.0;
                const double hi = (rep % 5 == 0) ? 1.0 : 0.25 * U(rng);
                g += gi;
                h += hi;
                q += gi * gi;
            }
            hp[b] = HistBin{g, h, c};
            qp[b].g = q;
        }
        double lg = 0.0, lh = 0.0, lq = 0.0;
        std::int32_t lc = 0;
        for (std::size_t b = 0; b < nb; ++b) {
            lg += hp[b].g;
            lh += hp[b].h;
            lc += hp[b].c;
            lq += qp[b].g;
        }
        UgNoise pq;
        pq.phi = phi;
        pq.mu = mu;
        pq.d0 = (rep % 7 == 0) ? std::numeric_limits<double>::infinity() : 3.5;
        pq.sh_r = (rep % 4 == 0) ? 0.0 : 0.5 + (rep % 2);
        pq.sh_hcap = (rep % 6 == 0) ? 0.0 : 0.25;
        pq.q_raw_h = (rep % 8) < 4;
        pq.welch = (rep % 9) < 3;
        const UgNoise* pqp = (rep % 10 == 0) ? nullptr : &pq;
        const std::size_t leaf = static_cast<std::size_t>(rep % 4);
        const double lam = (rep % 11 == 0) ? 0.0 : 1.0;
        const std::int32_t min_c = 1 + rep % 3;
        const double ps = 0.3 * U(rng);
        Out a(nb + 1U), r(nb + 1U);
        miter::sym_detail::sym_accum_leaf_ugain(hp.data(), qp.data(), T, check_nan, T + 1U, lg, lh,
                                                lc, lq, ps, lam, 1e-3, min_c, a.totB.data(),
                                                a.badB.data(), a.anyB.data(), a.totA.data(),
                                                a.badA.data(), a.anyA.data(), pqp, leaf);
        ugain_ref(hp.data(), qp.data(), T, check_nan, T + 1U, lg, lh, lc, lq, ps, lam, 1e-3, min_c,
                  r.totB.data(), r.badB.data(), r.anyB.data(), r.totA.data(), r.badA.data(),
                  r.anyA.data(), pqp, leaf);
        ASSERT_EQ(0, std::memcmp(a.totB.data(), r.totB.data(), a.totB.size() * sizeof(double)));
        ASSERT_EQ(0, std::memcmp(a.totA.data(), r.totA.data(), a.totA.size() * sizeof(double)));
        ASSERT_EQ(a.badB, r.badB);
        ASSERT_EQ(a.anyB, r.anyB);
        ASSERT_EQ(a.badA, r.badA);
        ASSERT_EQ(a.anyA, r.anyA);
        ++n_cases;
    }
    EXPECT_EQ(n_cases, 400);
}

TEST(BrdSpeed, ObledgeSampleKeepsEveryStrideValue) {
    namespace eo = miter::exp_obl;
    std::vector<std::int64_t> v(eo::kEdgeSample);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<std::int64_t>(i * 3);
    }
    EXPECT_EQ(eo::obl_edge_sample(v.data(), v.size()), v.size()); // at most kEdgeSample: all
    EXPECT_EQ(v[5], 15);
    const std::size_t nv = 5332U; // stride 3
    std::vector<std::int64_t> w(nv);
    for (std::size_t i = 0; i < nv; ++i) {
        w[i] = static_cast<std::int64_t>(nv - i);
    }
    const std::size_t ns = eo::obl_edge_sample(w.data(), nv);
    EXPECT_EQ(ns, (nv + 2U) / 3U);
    EXPECT_LE(ns, eo::kEdgeSample);
    for (std::size_t i = 0; i < ns; ++i) {
        EXPECT_EQ(w[i], static_cast<std::int64_t>(nv - 3U * i));
    }
}

} // namespace

namespace {

TEST(BrdSpeed, Log1pDetMatchesLibm) {
    namespace en = miter::exp_noise;
    double worst = 0.0;
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> U(-40.0, 40.0);
    for (int i = 0; i < 200000; ++i) {
        const double x = std::exp(U(rng)); // 4e-18 .. 2e17
        const double a = en::log1p_det(x);
        const double r = std::log1p(x);
        worst = std::max(worst, std::fabs(a - r) / r);
    }
    for (const double x : {0.0, 1e-300, 5e-324, 1e-16, 0.5, 1.0, 0.41421356237309503, 3.0, 1e300,
                           std::numeric_limits<double>::max()}) {
        const double r = std::log1p(x);
        const double a = en::log1p_det(x);
        if (r == 0.0) {
            EXPECT_EQ(a, 0.0);
        } else {
            worst = std::max(worst, std::fabs(a - r) / r);
        }
    }
    EXPECT_LT(worst, 1e-14);
    std::printf("log1p_det worst relative error %.3g\n", worst);
}

} // namespace
