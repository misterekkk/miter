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

// MITER_EXP_EBLEAF sand (1): a leaf's noise variance of G is Q = sum g^2 (sandwich). sand1 (2):
// Q - G^2 (n - 1) / n^2, the centered sum of squares plus one row's worth of the leaf's own signal
// (G / n)^2; >= (G / n)^2 >= 0 since Q >= G^2 / n. n = rows.
inline double sand_q(int kind, double Q, double G, double n) noexcept {
    if (kind == 2 && n > 0.0) {
        return std::max(Q - G * G * (n - 1.0) / (n * n), 0.0);
    }
    return Q;
}

// MITER_EXP_EBLEAF ml: level k's between-sibling variance tau^2 by maximum likelihood on the
// sibling contrasts (see ebleaf_post). Node sums laid out depth by depth (depth j at 2^j - 1).
// start: the moments estimate (fixed-point start). Returns >= 0.
inline double ml_contrast_tau2(std::size_t k, const double* nh, const double* ng, const double* nhp,
                               double start) noexcept {
    double c2h[128];
    double s2[128];
    std::size_t m = 0U;
    const std::size_t a0 = (std::size_t{1} << (k + 1U)) - 1U;
    for (std::size_t u = 0; u < (std::size_t{1} << k); ++u) {
        const std::size_t a = a0 + 2U * u;
        const std::size_t b = a + 1U;
        if (!(nh[a] > 0.0) || !(nh[b] > 0.0)) {
            continue;
        }
        const double c = ng[a] / nh[a] - ng[b] / nh[b];
        const double s =
            std::max(nhp[a], 0.0) / (nh[a] * nh[a]) + std::max(nhp[b], 0.0) / (nh[b] * nh[b]);
        c2h[m] = 0.5 * (c * c - s);
        s2[m] = s;
        ++m;
    }
    if (m == 0U) {
        return 0.0;
    }
    double x = std::max(start, 0.0);
    for (int it = 0; it < 200; ++it) {
        // Weights relative to the smallest variance (<= 1, no overflow).
        double vmin = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            const double v = s2[j] + 2.0 * x;
            vmin = (j == 0U || v < vmin) ? v : vmin;
        }
        vmin = std::max(vmin, 1e-300);
        double sw = 0.0;
        double swt = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            const double q = vmin / std::max(s2[j] + 2.0 * x, 1e-300);
            const double w = q * q;
            sw += w;
            swt += w * c2h[j];
        }
        const double nx = (sw > 0.0) ? std::max(swt / sw, 0.0) : 0.0;
        const bool done = std::abs(nx - x) <= 1e-12 * std::max(nx, 1e-300);
        x = nx;
        if (done) {
            break;
        }
    }
    return x;
}

// MITER_EXP_EBLEAF: the posterior means of a symmetric tree's D-level leaves (2^D, leaf id =
// parent << 1 | side) under an empirical-Bayes prior estimated from the same tree.
// Observation per leaf: v_l = G_l / H_l with noise variance phi_l / H_l (phi_l: the Smyth fit
// over the final leaves). bar[d] (d < D): the expected null winner's gain of level d (MAXT's
// kappa tau_d nu_d; 0 when MAXT is off), i.e. the selection optimism a pure-noise level shows.
// flat (mode 1 without, 2 with bar): mu_l ~ N(m, tau^2), m = sum G / sum H; tau^2 by moments,
//   (sum_l (G_l^2 - H_l phi_l) / H_l - (G^2 - H phibar) / H - sum_d bar_d) / (H - sum H_l^2 / H),
//   truncated at 0; posterior m + B_l (v_l - m), B_l = H_l tau^2 / (H_l tau^2 + phi_l).
//   With tau^2 the prior's lambda is phi_l / tau^2: an estimated L2.
// hier (mode 3 with, 4 without bar): mu at a depth-(d+1) node = its parent's mu + delta,
//   delta ~ N(0, tau_{d+1}^2) per level, the root mean flat; tau_{d+1}^2 from level d's
//   debiased gain minus bar_d over its expectation 2 tau^2 sum_p H_a H_b / H_p; the posterior
//   means by Gaussian message passing up and down the tree (exact for this model).
// ml (hier modes; the bar is then unused): tau_{d+1}^2 by maximum likelihood on level d's sibling
//   contrasts instead of the moments above. Each parent p with both children a, b non-empty gives
//   c_p = v_a - v_b ~ N(0, s_p^2 + 2 tau^2), s_p^2 = r_a + r_b (r = sum H phi / H^2, the children's
//   noise variances), independent of the parent's mean. The ML equation
//   sum_p ((c_p^2 - s_p^2) / 2 - tau^2) / (s_p^2 + 2 tau^2)^2 = 0 weights each contrast by its
//   precision, so a node with tiny H (huge r) cannot carry tau^2 (the moments weight it by H_a H_b
//   / H_p and divide by the same H). Solved by the fixed point tau^2 <- max(0, weighted mean of
//   (c_p^2 - s_p^2) / 2), started at the moments value; at most 200 steps, serial.
// Leaves with H <= 0 get 0. Serial, O(2^D): thread-count independent.
inline void ebleaf_post(int mode, std::size_t D, const double* G, const double* H,
                        const double* phi, const double* bar, double* post,
                        double* tau2_out = nullptr, bool ml = false) noexcept {
    const std::size_t L = std::size_t{1} << D;
    constexpr double kTiny = 1e-300;
    const bool use_bar = (mode == 2 || mode == 3);
    if (mode == 1 || mode == 2) {
        double gt = 0.0;
        double ht = 0.0;
        double hphi = 0.0;
        double h2 = 0.0;
        double s0 = 0.0;
        for (std::size_t l = 0; l < L; ++l) {
            if (H[l] > 0.0) {
                gt += G[l];
                ht += H[l];
                hphi += H[l] * phi[l];
                h2 += H[l] * H[l];
                s0 += (G[l] * G[l] - H[l] * phi[l]) / H[l];
            }
        }
        if (!(ht > 0.0)) {
            for (std::size_t l = 0; l < L; ++l) {
                post[l] = 0.0;
            }
            return;
        }
        s0 -= (gt * gt - hphi) / ht;
        if (use_bar) {
            for (std::size_t d = 0; d < D; ++d) {
                s0 -= bar[d];
            }
        }
        const double w = ht - h2 / ht;
        const double tau2 = (w > 0.0 && s0 > 0.0) ? s0 / w : 0.0;
        if (tau2_out != nullptr) {
            tau2_out[0] = tau2;
        }
        const double m = gt / ht;
        for (std::size_t l = 0; l < L; ++l) {
            if (!(H[l] > 0.0)) {
                post[l] = 0.0;
                continue;
            }
            const double th = tau2 * H[l];
            const double b = (th + phi[l] > 0.0) ? th / (th + phi[l]) : 1.0;
            post[l] = m + b * (G[l] / H[l] - m);
        }
        return;
    }
    // hier: node sums per depth (depth k has 2^k nodes; arrays laid out depth by depth).
    double ng[511];
    double nh[511];
    double nhp[511]; // sum H phi
    const auto off = [](std::size_t k) { return (std::size_t{1} << k) - 1U; };
    for (std::size_t l = 0; l < L; ++l) {
        const double hl = (H[l] > 0.0) ? H[l] : 0.0;
        ng[off(D) + l] = (hl > 0.0) ? G[l] : 0.0;
        nh[off(D) + l] = hl;
        nhp[off(D) + l] = hl * phi[l];
    }
    for (std::size_t k = D; k-- > 0;) {
        for (std::size_t u = 0; u < (std::size_t{1} << k); ++u) {
            const std::size_t a = off(k + 1) + 2U * u;
            ng[off(k) + u] = ng[a] + ng[a + 1U];
            nh[off(k) + u] = nh[a] + nh[a + 1U];
            nhp[off(k) + u] = nhp[a] + nhp[a + 1U];
        }
    }
    const auto energy = [&](std::size_t i) {
        return (nh[i] > 0.0) ? (ng[i] * ng[i] - nhp[i]) / nh[i] : 0.0;
    };
    double tau2[9] = {};
    for (std::size_t k = 0; k < D; ++k) {
        double s = 0.0;
        double den = 0.0;
        for (std::size_t u = 0; u < (std::size_t{1} << k); ++u) {
            const std::size_t p = off(k) + u;
            const std::size_t a = off(k + 1) + 2U * u;
            s += energy(a) + energy(a + 1U) - energy(p);
            if (nh[a] > 0.0 && nh[a + 1U] > 0.0) {
                den += 2.0 * nh[a] * nh[a + 1U] / nh[p];
            }
        }
        if (use_bar && !ml) {
            s -= bar[k];
        }
        tau2[k + 1] = (den > 0.0 && s > 0.0) ? s / den : 0.0;
        if (ml) {
            tau2[k + 1] = ml_contrast_tau2(k, nh, ng, nhp, tau2[k + 1]);
        }
        if (tau2_out != nullptr) {
            tau2_out[k + 1] = tau2[k + 1];
        }
    }
    // Upward messages about each node's mu: mean y, variance r (has = some rows below).
    double y[511];
    double r[511];
    bool has[511];
    for (std::size_t l = 0; l < L; ++l) {
        const std::size_t i = off(D) + l;
        has[i] = nh[i] > 0.0;
        y[i] = has[i] ? ng[i] / nh[i] : 0.0;
        r[i] = has[i] ? std::max(nhp[i] / nh[i], 0.0) / nh[i] : 0.0;
        if (has[i] && !(r[i] > kTiny)) {
            r[i] = kTiny;
        }
    }
    for (std::size_t k = D; k-- > 0;) {
        for (std::size_t u = 0; u < (std::size_t{1} << k); ++u) {
            const std::size_t p = off(k) + u;
            double prec = 0.0;
            double num = 0.0;
            for (std::size_t j = 0; j < 2U; ++j) {
                const std::size_t c = off(k + 1) + 2U * u + j;
                if (has[c]) {
                    const double w = 1.0 / std::max(r[c] + tau2[k + 1], kTiny);
                    prec += w;
                    num += w * y[c];
                }
            }
            has[p] = prec > 0.0;
            y[p] = has[p] ? num / prec : 0.0;
            r[p] = has[p] ? 1.0 / prec : 0.0;
        }
    }
    // Downward: the posterior of each node (mean a, variance b).
    double a[511];
    double b[511];
    a[0] = y[0];
    b[0] = r[0];
    for (std::size_t k = 0; k < D; ++k) {
        for (std::size_t u = 0; u < (std::size_t{1} << k); ++u) {
            const std::size_t p = off(k) + u;
            for (std::size_t j = 0; j < 2U; ++j) {
                const std::size_t c = off(k + 1) + 2U * u + j;
                if (!has[c] || !has[p]) {
                    a[c] = 0.0;
                    b[c] = 0.0;
                    continue;
                }
                const double rc = std::max(r[c] + tau2[k + 1], kTiny);
                const double pex = 1.0 / std::max(b[p], kTiny) - 1.0 / rc;
                if (!(pex > 1e-12 / std::max(b[p], kTiny))) {
                    a[c] = y[c]; // nothing above but this child's own rows
                    b[c] = r[c];
                    continue;
                }
                const double aex = (a[p] / std::max(b[p], kTiny) - y[c] / rc) / pex;
                const double pv = 1.0 / pex + tau2[k + 1];
                const double bc = 1.0 / (1.0 / pv + 1.0 / r[c]);
                a[c] = bc * (aex / pv + y[c] / r[c]);
                b[c] = bc;
            }
        }
    }
    for (std::size_t l = 0; l < L; ++l) {
        const std::size_t i = off(D) + l;
        post[l] = has[i] ? a[i] : 0.0;
    }
}

} // namespace miter::exp_noise
