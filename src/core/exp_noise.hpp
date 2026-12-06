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
inline void node_var(double n, double G, double H, double Q, double& s2, double& d) noexcept {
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
// G, H, Q: sums over those rows. Nodes with cnt <= 0 get s0^2.
inline NoiseFit fit_level(std::size_t n_lv, const double* cnt, const double* G, const double* H,
                          const double* Q, double* phi_out) noexcept {
    double s2[256];
    double d[256];
    const std::size_t m = (n_lv < 256U) ? n_lv : 256U;
    for (std::size_t l = 0; l < m; ++l) {
        node_var(cnt[l], G[l], H[l], Q[l], s2[l], d[l]);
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

} // namespace miter::exp_noise
