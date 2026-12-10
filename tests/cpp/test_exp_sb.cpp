// MITER_EXP_BRD=sbtau: exp_sb's Strawderman-Berger posterior mean E[u | c, df] against mpmath's
// regularized incomplete gamma at 40 digits (notes/port_fix/ref/sb_ref.py), and sb_tau2's form.
#include <gtest/gtest.h>

#include "core/exp_sb.hpp"

namespace {

struct SbCase {
    double c;
    double df;
    double eu;
};

const SbCase kCases[] = {
    {0.0, 1.0, 0.6},
    {1e-06, 1.0, 0.5999999657142849},
    {0.3, 1.0, 0.5896482689590313},
    {1.0, 1.0, 0.5650504956281978},
    {2.0, 1.0, 0.5292001727788437},
    {3.0, 1.0, 0.49314033457613526},
    {5.0, 1.0, 0.4231715519805745},
    {9.5, 1.0, 0.2940045605696814},
    {30.0, 1.0, 0.09999866314575435},
    {200.0, 1.0, 0.015},
    {5000.0, 1.0, 0.0006},
    {0.5, 3.0, 0.7027284700606208},
    {4.0, 3.0, 0.6109364950486328},
    {12.0, 7.0, 0.6066775515413804},
    {40.0, 7.0, 0.22499366021698491},
    {2.0, 30.0, 0.9379518569410287},
    {31.0, 30.0, 0.821892633545827},
    {33.0, 30.0, 0.8056409510278972},
    {90.0, 30.0, 0.35555541801318724},
    {1.0, 255.0, 0.9922485241975666},
    {300.0, 255.0, 0.8504976606638002},
    {100000.0, 2.0, 4e-05},
};

} // namespace

TEST(ExpSb, PosteriorMeanMatchesReference) {
    for (const SbCase& k : kCases) {
        const double eu = miter::exp_sb::sb_eu(k.c, k.df);
        EXPECT_NEAR(eu, k.eu, 1e-12 * k.eu) << "c=" << k.c << " df=" << k.df;
    }
}

TEST(ExpSb, TauFormAndLimits) {
    using miter::exp_sb::sb_b;
    using miter::exp_sb::sb_tau2;
    // At c = 0, df = 1: B = 1 - 0.6 = 0.4 (Gemini's "B_SB(0, 1) = 0.40").
    EXPECT_NEAR(sb_b(0.0, 1.0), 0.4, 1e-15);
    // Strong signal: B ~ 1 - (df + 2) / c.
    EXPECT_NEAR(sb_b(5000.0, 1.0), 1.0 - 3.0 / 5000.0, 1e-12);
    // tau^2 = gamma nu / W with B_eff = q B_SB.
    const double b = 0.5 * sb_b(10.0, 1.0);
    EXPECT_NEAR(sb_tau2(10.0, 1.0, 0.5, 2.0, 4.0), b / (1.0 - b) * 0.5, 1e-15);
    EXPECT_EQ(sb_tau2(10.0, 1.0, 0.0, 2.0, 4.0), 0.0);
    EXPECT_EQ(sb_tau2(10.0, 1.0, 0.5, 2.0, 0.0), 0.0);
    // E[u] falls as c grows (both evaluation regimes, across z = a + 1).
    double prev = 1.0;
    for (int i = 0; i <= 400; ++i) {
        const double eu = miter::exp_sb::sb_eu(0.25 * i, 3.0);
        EXPECT_LE(eu, prev + 1e-15);
        prev = eu;
    }
}
