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
inline double sec_h(double G, double H, double R, double L = 0.0) noexcept {
    if (!(R > 0.0) || !(H > 0.0)) {
        return H;
    }
    const double x = R * std::fabs(G) / H;
    if (!(x > 0.0)) {
        return H;
    }
    double s = std::isfinite(x) ? H * (x / std::log1p(x))
                                : R * std::fabs(G) / std::log1p(std::numeric_limits<double>::max());
    if (L > 0.0 && s > L) {
        s = std::max(L, H);
    }
    return s;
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
    double s2[256];
    double d[256];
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
    return H * (d0 * phi_p + S * c / H) / (d0 + c - 1.0);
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
