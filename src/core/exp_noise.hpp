#pragma once

// MITER_EXP_UGAIN=pq (research switch, off by default; notes/full/NOISE_AUDIT.md): one noise
// estimate for the symmetric tree's statistics. The noise model is Var(g_i) = h_i * phi (phi =
// dispersion per unit hessian: sigma^2 for squared loss, about 1 for a calibrated log loss), so a
// node's gradient sum has noise variance H * phi. phi is estimated per node from the node's
// within-node spread and moderated by empirical Bayes across the level's nodes (Smyth 2004): with
// d_l = n_l - 1 and s_l^2 = S_l n_l / (d_l H_l), S_l = Q_l - G_l^2 / n_l (Q = sum g^2),
//   phi_l = (d0 s0^2 + d_l s_l^2) / (d0 + d_l),
// where (d0, s0^2) are fitted by the moments of log s_l^2 (digamma / trigamma); d0 = +inf when the
// spread of log s_l^2 is no larger than its sampling spread (every phi_l = s0^2). The "pooled-noise
// Q" of a node is then H * phi (instead of its own Q = sum g^2, which on a node of a few extreme
// rows equals G^2 and cancels a real signal).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace miter::exp_noise {

// digamma psi(x), x > 0 (recurrence to x >= 10, then the asymptotic series).
inline double digamma(double x) noexcept {
    double r = 0.0;
    while (x < 10.0) {
        r -= 1.0 / x;
        x += 1.0;
    }
    const double f = 1.0 / (x * x);
    return r + std::log(x) - 0.5 / x -
           f * (1.0 / 12.0 - f * (1.0 / 120.0 - f * (1.0 / 252.0 - f * (1.0 / 240.0))));
}

// trigamma psi'(x), x > 0.
inline double trigamma(double x) noexcept {
    double r = 0.0;
    while (x < 10.0) {
        r += 1.0 / (x * x);
        x += 1.0;
    }
    const double f = 1.0 / (x * x);
    return r + 1.0 / x + 0.5 * f +
           (1.0 / x) * f * (1.0 / 6.0 - f * (1.0 / 30.0 - f * (1.0 / 42.0 - f * (1.0 / 30.0))));
}

// tetragamma psi''(x), x > 0.
inline double tetragamma(double x) noexcept {
    double r = 0.0;
    while (x < 10.0) {
        r -= 2.0 / (x * x * x);
        x += 1.0;
    }
    const double f = 1.0 / (x * x);
    return r - f - f / x - 0.5 * f * f + f * f * f * (1.0 / 6.0 - f * (1.0 / 6.0 - f * 0.3));
}

// The x > 0 with trigamma(x) = y (limma's trigammaInverse: Newton on 1 / trigamma).
inline double trigamma_inverse(double y) noexcept {
    if (!(y > 0.0) || !std::isfinite(y)) {
        return std::numeric_limits<double>::infinity();
    }
    if (y > 1e7) {
        return 1.0 / std::sqrt(y);
    }
    if (y < 1e-6) {
        return 1.0 / y;
    }
    double x = 0.5 + 1.0 / y;
    for (int it = 0; it < 50; ++it) {
        const double tri = trigamma(x);
        const double dif = tri * (1.0 - tri / y) / tetragamma(x);
        x += dif;
        if (-dif / x < 1e-8) {
            break;
        }
    }
    return x;
}

// MITER_EXP_SMALLH (research switch, off by default; notes/smallh/): the secant information of a
// unit (leaf, node, category bin) with gradient sum G and hessian sum H, for a loss whose third
// derivative is bounded by its second, |l3| <= R l2 (log loss: R = 1; miter's softmax hessian
// 2p(1-p) is twice the coordinate's p(1-p), so R = 1/2 in its units; squared loss: R = 0).
//   H~ = H x / log(1 + x),  x = R |G| / H.
// H at the current score is the unit's information only for a small step. The step -G / H~ =
// -sign(G) log(1 + x) / R minimises the self-concordant upper bound of the unit's loss (the
// trust-region step; Newton's -G / H as x -> 0), and H~ = |G| / |step| is the mean curvature along
// it (the secant). Rows the model calls certain and gets wrong (p ~ 0, y = 1) have H ~ 0 and
// |G| ~ rows: H~ ~ rows / log(1 / p), the information they carry once the step has moved them
// toward their own rate, not the ~0 of the stale score. Under SMALLH every estimate that uses H
// as a unit's information (leaf step, gain, pooled noise Q = H phi, the Smyth variance
// S n / (d H), A2, the EBCAT weights, nu) uses H~. H <= H~ <= H + R |G| / 2. R = 0, G = 0 or
// H <= 0 give H back unchanged (bit-identical for squared loss).
// L > 0: the unit's smoothness bound, L = rows * sup h (log loss: n / 4; miter's softmax: n / 2;
// i.e. n / (4 R)), caps H~ at max(H, L). No row's information exceeds sup h, so neither can the
// unit's; and -G / L is the descent-lemma step, always safe. min(H~, L) is the larger of the two
// safe steps (trust-region and gradient): near p = 1/2, where H ~ L, it is Newton again. L <= 0: no
// cap (sample weights: rows * sup h is not known from the histograms).
// log(1 + x) for finite x >= 0 in plain arithmetic (no libm), the same bits on every platform
// and vectorizable (brd-speed round 2). 1 + x = m 2^k with m in [sqrt(1/2), sqrt(2)); log m =
// 2 atanh(s), s = (m - 1) / (m + 1), |s| <= 0.1716, by its series to s^23 (Estrin) (truncation <
// 1e-17 relative); the rounding of 1 + x is corrected by (x - (u - 1)) / u. Relative error ~1e-16
// (gtest BrdSpeed.Log1pDet against std::log1p).
inline double log1p_det(double x) noexcept {
    const double u = 1.0 + x;
    const auto bits = std::bit_cast<std::uint64_t>(u);
    const auto k0 = static_cast<std::int64_t>((bits >> 52U) & 0x7ffU) - 1023;
    double m = std::bit_cast<double>((bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);
    const bool big = m > 1.4142135623730951;
    m = big ? m * 0.5 : m;
    const double k = static_cast<double>(big ? k0 + 1 : k0);
    const double f = m - 1.0;
    const double sv = f / (2.0 + f);
    const double z = sv * sv;
    // p(z) = sum_{j=0..10} z^j / (2j + 3) by Estrin's scheme (short dependency chain).
    const double z2 = z * z;
    const double z4 = z2 * z2;
    const double z8 = z4 * z4;
    const double e0 = (1.0 / 3.0) + z * (1.0 / 5.0);
    const double e1 = (1.0 / 7.0) + z * (1.0 / 9.0);
    const double e2 = (1.0 / 11.0) + z * (1.0 / 13.0);
    const double e3 = (1.0 / 15.0) + z * (1.0 / 17.0);
    const double e4 = (1.0 / 19.0) + z * (1.0 / 21.0);
    const double f0 = e0 + z2 * e1;
    const double f1 = e2 + z2 * e3;
    const double f2 = e4 + z2 * (1.0 / 23.0);
    const double p = (f0 + z4 * f1) + z8 * f2;
    const double logm = 2.0 * sv + 2.0 * sv * (z * p);
    const double c = (x - (u - 1.0)) / u; // 0 when 1 + x is exact
    constexpr double kLn2Hi = 6.93147180369123816490e-01;
    constexpr double kLn2Lo = 1.90821492927058770002e-10;
    return k * kLn2Hi + (logm + (c + k * kLn2Lo));
}

// brd-speed round 2: the log is log1p_det (portable, the same bits on every platform).
inline double sec_h(double G, double H, double R, double L = 0.0) noexcept {
    if (!(R > 0.0) || !(H > 0.0)) {
        return H;
    }
    const double x = R * std::fabs(G) / H;
    if (!(x > 0.0)) {
        return H;
    }
    // H x / log1p(x) = R |G| / log1p(x): one division fewer (brd-speed round 2).
    double s = std::isfinite(x) ? R * std::fabs(G) / log1p_det(x)
                                : R * std::fabs(G) / log1p_det(std::numeric_limits<double>::max());
    if (L > 0.0 && s > L) {
        s = std::max(L, H);
    }
    return s;
}

// MITER_EXP_BRD=catsc (research switch, off by default; notes/miter_v2/PORT_W1.md, BRD v2.1 §6.2):
// twice the self-concordant log-likelihood gain of a unit (bin, leaf) with gradient sum G and
// hessian sum H, for a loss with |l3| <= R l2:
//   2LL_sc = (2 H / R^2) [(1 + x) log(1 + x) - x],  x = R |G| / H,
// floored by G^2 / max(H, L) (the descent-lemma gain; L = the unit's smoothness cap; L <= 0: no
// floor, since G^2 / H alone is the unbounded Newton gain the formula replaces).
// x -> 0: G^2 / H (Newton). Large x: ~ 2 |G| log(1 + x) / R, twice G^2 / sec_h(G, H, R) =
// |G| log(1 + x) / R: a quadratic form G^2 / H~ with the secant information halves the gain of
// confidently wrong units. R = 0 or H <= 0: G^2 / H (H > 0) or 0. The formula follows the
// prototype's _sc_2ll_arr (notes/gemini_brd_v21/fast_kernels.py), including its series below
// x = 1e-4 and its cap of x at 1e12.
inline double sc_2ll(double G, double H, double R, double L = 0.0) noexcept {
    if (!(H > 0.0)) {
        return 0.0;
    }
    const double g2h = G * G / H;
    if (!(R > 0.0)) {
        return g2h;
    }
    const double x = std::min(R * std::fabs(G) / H, 1e12);
    const double psi = (x > 1e-4) ? (1.0 + x) * std::log1p(x) - x : 0.5 * x * x - (x * x * x) / 6.0;
    const double t_sc = (2.0 * H / (R * R)) * psi;
    if (!(L > 0.0)) {
        return t_sc; // no smoothness cap known (sample weights): G^2 / H would undo the bound
    }
    return std::max(t_sc, G * G / std::max(H, L));
}

// MITER_EXP_BRD=phi (research switch, off by default; BRD v2.1 F2b "eb_var"): one classification
// dispersion phi for all leaves of a level, the empirical-Bayes shrink of the pooled ratio
// phi_raw = S / U toward the nominal 1 with kappa prior pseudo-observations, weighted by the
// sampling variance of S itself (no floor at 1, no fixed pull):
//   r_i = g_i - h_i mu_l (mu_l = G_l / H_l), u_i = u_ratio h_i (the nominal Var(g_i)),
//   S = sum r_i^2, U = sum_l (U_l - sum_{i in l} h_i u_i / H_l) (the leaf-mean-centred U),
//   over the leaves with >= 2 rows, H_l > 0 and that U term > 0;
//   V_S = sum (r_i^2 - phi_raw u_i)^2, n_eff = U^2 / (V_S + 1),
//   phi = max((n_eff phi_raw + kappa) / (n_eff + kappa), 1e-4) (1 when U <= 0).
// Returned in the engine's units, phi * u_ratio, so that H phi is the pooled noise Q of a unit.
// u_ratio = Var(g_i) / h_i at the nominal dispersion: 1 for binary log loss, 1/2 for miter's
// softmax (hessian 2p(1-p), Var(g) = p(1-p)). Unweighted rows only (the "+ 1" is the prototype's
// w_scale^4 at unit weights). skip[t] != 0: the row is left out (nullptr: none). Two passes over
// the rows, in row order: thread-count independent.
inline double eb_var_phi(std::size_t n_rows, const float* g, const float* h,
                         const std::uint8_t* leaf_ids, const std::uint8_t* skip, std::size_t n_lv,
                         double u_ratio, double kappa) noexcept {
    double cnt[256] = {};
    double G[256] = {};
    double H[256] = {};
    double H2[256] = {};
    const std::size_t m = (n_lv < 256U) ? n_lv : 256U;
    for (std::size_t t = 0; t < n_rows; ++t) {
        if (skip != nullptr && skip[t] != 0U) {
            continue;
        }
        const std::uint8_t l = leaf_ids[t];
        const auto hv = static_cast<double>(h[t]);
        cnt[l] += 1.0;
        G[l] += static_cast<double>(g[t]);
        H[l] += hv;
        H2[l] += hv * hv;
    }
    double mu[256] = {};
    bool good[256] = {};
    double U = 0.0;
    for (std::size_t l = 0; l < m; ++l) {
        if (cnt[l] >= 2.0 && H[l] > 0.0) {
            const double ue = u_ratio * (H[l] - H2[l] / H[l]);
            if (ue > 1e-18) {
                good[l] = true;
                mu[l] = G[l] / H[l];
                U += ue;
            }
        }
    }
    if (!(U > 0.0)) {
        return u_ratio;
    }
    double S = 0.0;
    for (std::size_t t = 0; t < n_rows; ++t) {
        if ((skip != nullptr && skip[t] != 0U) || !good[leaf_ids[t]]) {
            continue;
        }
        const double r = static_cast<double>(g[t]) - static_cast<double>(h[t]) * mu[leaf_ids[t]];
        S += r * r;
    }
    const double phi_raw = S / U;
    double vs = 0.0;
    for (std::size_t t = 0; t < n_rows; ++t) {
        if ((skip != nullptr && skip[t] != 0U) || !good[leaf_ids[t]]) {
            continue;
        }
        const double r = static_cast<double>(g[t]) - static_cast<double>(h[t]) * mu[leaf_ids[t]];
        const double e = r * r - phi_raw * u_ratio * static_cast<double>(h[t]);
        vs += e * e;
    }
    const double n_eff = U * U / (vs + 1.0);
    double phi = (n_eff * phi_raw + kappa) / (n_eff + kappa);
    if (!std::isfinite(phi)) {
        phi = 1.0;
    }
    return std::max(phi, 1e-4) * u_ratio;
}

struct NoiseFit {
    double d0 = std::numeric_limits<double>::infinity(); // prior degrees of freedom
    double s02 = 0.0;                                    // prior variance (per unit hessian)
};

// Smyth's moment fit over the groups with d_j > 0 and 0 < s2_j < inf. Fewer than two such groups:
// d0 = +inf and s0^2 from the one group (or 0 with none).
inline NoiseFit smyth_fit(std::size_t n, const double* s2, const double* d) noexcept {
    NoiseFit fit;
    double e_sum = 0.0;
    double tri_sum = 0.0;
    std::size_t k = 0U;
    double e_val[256];
    for (std::size_t j = 0; j < n && k < 256U; ++j) {
        if (d[j] > 0.0 && s2[j] > 0.0 && std::isfinite(s2[j])) {
            const double hd = 0.5 * d[j];
            const double e = std::log(s2[j]) - digamma(hd) + std::log(hd);
            e_val[k++] = e;
            e_sum += e;
            tri_sum += trigamma(hd);
        }
    }
    if (k == 0U) {
        return fit;
    }
    const double kd = static_cast<double>(k);
    const double emean = e_sum / kd;
    if (k < 2U) {
        fit.s02 = std::exp(emean);
        return fit;
    }
    double ss = 0.0;
    for (std::size_t j = 0; j < k; ++j) {
        ss += (e_val[j] - emean) * (e_val[j] - emean);
    }
    const double evar = ss / (kd - 1.0) - tri_sum / kd;
    if (evar > 0.0) {
        fit.d0 = 2.0 * trigamma_inverse(evar);
        fit.s02 = std::exp(emean + digamma(0.5 * fit.d0) - std::log(0.5 * fit.d0));
    } else {
        fit.s02 = std::exp(emean);
    }
    if (!std::isfinite(fit.s02)) {
        fit.s02 = 0.0;
    }
    return fit;
}

// One node's (unmoderated) variance per unit hessian and its degrees of freedom from (n, G, H, Q):
// s2 = (Q - G^2 / n) n / ((n - 1) H), d = n - 1; d = 0 when n < 2 or H <= 0.
// MITER_EXP_SMALLH: R > 0 divides by the secant information sec_h(G, H, R) instead of H.
// hcap > 0: the cap L = n hcap (sec_h).
inline void node_var(double n, double G, double H, double Q, double& s2, double& d, double R = 0.0,
                     double hcap = 0.0) noexcept {
    H = sec_h(G, H, R, n * hcap);
    if (!(n >= 2.0) || !(H > 0.0)) {
        s2 = 0.0;
        d = 0.0;
        return;
    }
    const double S = std::max(Q - G * G / n, 0.0);
    d = n - 1.0;
    s2 = S * n / (d * H);
}

// Moderated (posterior) phi of a node with variance s2 on d degrees of freedom.
inline double moderate(const NoiseFit& fit, double s2, double d) noexcept {
    if (!(d > 0.0) || std::isinf(fit.d0)) {
        return fit.s02;
    }
    return (fit.d0 * fit.s02 + d * s2) / (fit.d0 + d);
}

// Fits (d0, s0^2) over n_lv nodes and writes each node's posterior phi_l. cnt: rows (as double),
// G, H, Q: sums over those rows. Nodes with cnt <= 0 get s0^2. R > 0: MITER_EXP_SMALLH (node_var).
inline NoiseFit fit_level(std::size_t n_lv, const double* cnt, const double* G, const double* H,
                          const double* Q, double* phi_out, double R = 0.0,
                          double hcap = 0.0) noexcept {
    double s2[256] = {}; // zeroed: GCC's -Wmaybe-uninitialized cannot see m <= n_lv
    double d[256] = {};
    const std::size_t m = (n_lv < 256U) ? n_lv : 256U;
    for (std::size_t l = 0; l < m; ++l) {
        node_var(cnt[l], G[l], H[l], Q[l], s2[l], d[l], R, hcap);
    }
    const NoiseFit fit = smyth_fit(m, s2, d);
    for (std::size_t l = 0; l < m; ++l) {
        phi_out[l] = moderate(fit, s2[l], d[l]);
    }
    return fit;
}

// A candidate child of parent node l: its pooled-noise Q = H_c * phi_c, with phi_c the child's own
// variance moderated toward its parent's posterior phi_p on the level's d0 (hierarchical prior).
// c <= 1 or d0 = inf: H_c * phi_p. With n rows, H_c phi_c = H_c (d0 phi_p + S n / H) / (d0 + n -
// 1).
inline double child_q(double phi_p, double d0, double G, double H, double c, double Q) noexcept {
    if (!(H > 0.0)) {
        return 0.0;
    }
    if (!(c >= 2.0) || std::isinf(d0)) {
        return H * phi_p;
    }
    const double S = std::max(Q - G * G / c, 0.0);
    return (H * d0 * phi_p + S * c) / (d0 + c - 1.0); // = H (d0 phi_p + S c / H) / (d0 + c - 1)
}

// MITER_EXP_SMALLH=eb: the between-leaf variance tau^2 of a tree's leaf effects theta_l (prior
// theta_l ~ N(0, tau^2), the prior ridge lambda already assumes) by DerSimonian-Laird moments over
// the leaves with rows: theta^_l = -G_l / Hs_l has variance phi_l / Hs_l given theta_l (Hs = the
// secant information), so with w_l = Hs_l / phi_l, E[sum w theta^^2] = tau^2 sum w + L:
//   tau^2 = max(0, (sum_l G_l^2 / (Hs_l phi_l) - L) / sum_l Hs_l / phi_l).
// The leaf's posterior mean is then -G_l / (Hs_l + phi_l / tau^2): a ridge whose lambda_l =
// phi_l / tau^2 is estimated from all leaves together, where A2's factor (1 - Hs phi / G^2) is
// the same shrink with tau^2 estimated from the one leaf alone. 0 when no leaf qualifies.
inline double leaf_tau2(std::size_t n_lv, const double* cnt, const double* G, const double* Hs,
                        const double* phi) noexcept {
    double q = 0.0;
    double w = 0.0;
    double k = 0.0;
    for (std::size_t l = 0; l < n_lv; ++l) {
        if (cnt[l] > 0.0 && Hs[l] > 0.0 && phi[l] > 0.0 && std::isfinite(phi[l])) {
            q += G[l] * G[l] / (Hs[l] * phi[l]);
            w += Hs[l] / phi[l];
            k += 1.0;
        }
    }
    if (!(w > 0.0)) {
        return 0.0;
    }
    const double t2 = (q - k) / w;
    return (t2 > 0.0 && std::isfinite(t2)) ? t2 : 0.0;
}

// MITER_EXP_SMALLH=eb: the extra ridge phi / tau^2 of a leaf (+inf when tau^2 = 0: no evidence of
// any leaf effect, the leaf value is 0).
inline double eb_lambda(double phi, double tau2) noexcept {
    if (!(tau2 > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    return (phi > 0.0) ? phi / tau2 : 0.0;
}

} // namespace miter::exp_noise
