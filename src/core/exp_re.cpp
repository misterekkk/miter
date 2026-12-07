#include "core/exp_re.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace miter::exp_re {

Config config_from_env() {
    Config c;
    const char* v = std::getenv("MITER_EXP_GT_M5"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return c;
    }
    std::string s(v);
    for (const char* sx : {"_orth", "_cre"}) {
        const std::string suf(sx);
        if (s.size() > suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
            (suf == "_orth" ? c.orth : c.cre) = true;
            s.resize(s.size() - suf.size());
        }
    }
    if (s == "off" || s == "0") {
        c.mode = Mode::Off;
    } else if (s == "offset") {
        c.mode = Mode::Offset;
    } else if (s == "schur") {
        c.mode = Mode::Schur;
    } else if (s == "whiten" || s == "1") {
        c.mode = Mode::Whiten;
    } else {
        throw std::invalid_argument("MITER_EXP_GT_M5 must be off, offset, schur or whiten (each "
                                    "optionally with _orth / _cre), got '" +
                                    std::string(v) + "'");
    }
    if (c.mode == Mode::Off) {
        c.orth = false;
        c.cre = false;
    }
    return c;
}

namespace {

inline double sigmoid(double s) noexcept {
    return 1.0 / (1.0 + std::exp(-s));
}

// In place Cholesky of the q x q SPD matrix C (lower triangle), with a relative jitter so that
// collinear covariates (a feature constant over groups, q close to n_groups) stay solvable.
void chol_jitter(std::vector<double>& C, std::size_t q) {
    double tr = 0.0;
    for (std::size_t i = 0; i < q; ++i) {
        tr += C[i * q + i];
    }
    const double jit = 1e-9 * (tr / static_cast<double>(std::max<std::size_t>(q, 1U)) + 1e-300);
    for (std::size_t i = 0; i < q; ++i) {
        C[i * q + i] += jit;
    }
    for (std::size_t j = 0; j < q; ++j) {
        double d = C[j * q + j];
        for (std::size_t k = 0; k < j; ++k) {
            d -= C[j * q + k] * C[j * q + k];
        }
        const double djj = std::sqrt(std::max(d, jit));
        C[j * q + j] = djj;
        for (std::size_t i = j + 1U; i < q; ++i) {
            double v = C[i * q + j];
            for (std::size_t k = 0; k < j; ++k) {
                v -= C[i * q + k] * C[j * q + k];
            }
            C[i * q + j] = v / djj;
        }
    }
}

// Solves (L L^T) x = b in place with the factor from chol_jitter.
void chol_solve(const std::vector<double>& Lf, std::size_t q, double* x) {
    for (std::size_t i = 0; i < q; ++i) {
        double v = x[i];
        for (std::size_t k = 0; k < i; ++k) {
            v -= Lf[i * q + k] * x[k];
        }
        x[i] = v / Lf[i * q + i];
    }
    for (std::size_t ii = q; ii-- > 0U;) {
        double v = x[ii];
        for (std::size_t k = ii + 1U; k < q; ++k) {
            v -= Lf[k * q + ii] * x[k];
        }
        x[ii] = v / Lf[ii * q + ii];
    }
}

} // namespace

void RandomEffects::init(Mode m, bool is_regression, std::span<const std::uint32_t> groups,
                         std::uint32_t n_grp, std::span<const double> scores,
                         std::span<const double> y, std::span<const double> sample_weight) {
    mode = m;
    regression = is_regression;
    n_groups = n_grp;
    grp = groups.data();
    b.assign(n_grp, 0.0);
    gsum.assign(n_grp, 0.0);
    hsum.assign(n_grp, 0.0);
    tau2 = 0.0;
    phi = 1.0;
    lambda = std::numeric_limits<double>::infinity();
    const std::size_t n = y.size();
    if (m == Mode::Off || n_grp < 2U || n_grp >= n) {
        mode = (m == Mode::Off) ? Mode::Off : m;
        return; // one group or singletons only: no within / between split, tau2 stays 0
    }
    // Working residuals r and weights u: regression r = y - F, u = w; logloss r = (y - p) / h,
    // u = w h (the IRLS working response). One-way ANOVA moments with weights u.
    const bool has_w = !sample_weight.empty();
    std::vector<double> ur(n_grp, 0.0);
    std::vector<double> cnt(n_grp, 0.0);
    double u_tot = 0.0;
    double ur_tot = 0.0;
    std::vector<double> r(n);
    std::vector<double> u(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double w = has_w ? sample_weight[i] : 1.0;
        if (regression) {
            r[i] = y[i] - scores[i];
            u[i] = w;
        } else {
            const double p = sigmoid(scores[i]);
            const double hh = std::max(p * (1.0 - p), 1e-12);
            r[i] = (y[i] - p) / hh;
            u[i] = w * hh;
        }
        hsum[grp[i]] += u[i];
        ur[grp[i]] += u[i] * r[i];
        cnt[grp[i]] += 1.0;
        u_tot += u[i];
        ur_tot += u[i] * r[i];
    }
    const double rbar = ur_tot / u_tot;
    double ssw = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = r[i] - ur[grp[i]] / hsum[grp[i]];
        ssw += u[i] * d * d;
    }
    double ssb = 0.0;
    double u2 = 0.0;
    for (std::uint32_t k = 0; k < n_grp; ++k) {
        if (hsum[k] > 0.0) {
            const double d = ur[k] / hsum[k] - rbar;
            ssb += hsum[k] * d * d;
            u2 += hsum[k] * hsum[k];
        }
    }
    const double kk = static_cast<double>(n_grp);
    // Within: Var e_i = phi / w_i, so E SSW = (n - K) phi.
    // Weak inverse-gamma prior on phi: one pseudo-row at the total residual variance s0^2, so phi
    // stays > 0 when the rows of a group are identical (a group-level label) and the within /
    // between split stays defined; negligible against n - K real degrees of freedom.
    double sst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sst += u[i] * (r[i] - rbar) * (r[i] - rbar);
    }
    prior_ss = sst / static_cast<double>(n - 1U);
    phi = regression ? (ssw + prior_ss) / static_cast<double>(n - n_grp + 1U) : 1.0;
    const double denom = u_tot - u2 / u_tot;
    tau2 = (denom > 0.0) ? std::max(0.0, (ssb - (kk - 1.0) * phi) / denom) : 0.0;
    std::fill(hsum.begin(), hsum.end(), 0.0);
    lambda = (tau2 > 0.0) ? phi / tau2 : std::numeric_limits<double>::infinity();
}

void RandomEffects::set_covariates(std::span<const double> xb, std::size_t q) {
    xq = q + 1U;
    xbar.assign(static_cast<std::size_t>(n_groups) * xq, 0.0);
    for (std::uint32_t k = 0; k < n_groups; ++k) {
        xbar[k * xq] = 1.0;
        for (std::size_t j = 0; j < q; ++j) {
            xbar[k * xq + 1U + j] = xb[k * q + j];
        }
    }
}

void RandomEffects::cre_project(std::vector<double>& v, const std::vector<double>& wk) const {
    const std::size_t q = xq;
    std::vector<double> C(q * q, 0.0);
    std::vector<double> r(q, 0.0);
    for (std::uint32_t k = 0; k < n_groups; ++k) {
        const double* x = xbar.data() + k * q;
        const double iw = 1.0 / wk[k];
        for (std::size_t i = 0; i < q; ++i) {
            r[i] += x[i] * v[k];
            for (std::size_t j = 0; j <= i; ++j) {
                C[i * q + j] += x[i] * x[j] * iw;
            }
        }
    }
    chol_jitter(C, q);
    chol_solve(C, q, r.data());
    for (std::uint32_t k = 0; k < n_groups; ++k) {
        const double* x = xbar.data() + k * q;
        double d = 0.0;
        for (std::size_t i = 0; i < q; ++i) {
            d += x[i] * r[i];
        }
        v[k] -= d / wk[k];
    }
}

double RandomEffects::em_step() {
    newton_step(step);
    for (std::uint32_t k = 0; k < n_groups; ++k) {
        b[k] += step[k];
    }
    return em_finish();
}

void RandomEffects::newton_step(std::vector<double>& out) {
    lambda = phi / tau2;
    out.resize(n_groups);
    for (std::uint32_t k = 0; k < n_groups; ++k) {
        const double den = hsum[k] + lambda;
        out[k] = -((gsum[k] + lambda * b[k]) / den);
    }
}

double RandomEffects::em_finish() {
    pvar.resize(n_groups);
    for (std::uint32_t k = 0; k < n_groups; ++k) {
        pvar[k] = phi / (hsum[k] + lambda); // posterior variance of b_k
    }
    if (cre && xq > 0U) {
        // The Newton step under X^T b = 0 (b was feasible): project in the metric H + lambda.
        std::vector<double> wk(n_groups);
        for (std::uint32_t k = 0; k < n_groups; ++k) {
            wk[k] = hsum[k] + lambda;
        }
        cre_project(b, wk);
        // tau2 below divides by n_groups, not by the n_groups - rank(X) free dimensions of the
        // constrained b with the constrained posterior variance (the REML-type count): that count
        // estimated tau2 closer to the truth, but the new-group loss got worse (confirm seeds
        // 200..209: binary +3.5% t 2.3, Mundlak +1.7% t 2.0; notes/grouped_temporal/m5, amendment 2
        // R2 failed), so the ML-type update stays.
    }
    double t_acc = 0.0;
    double hv_acc = 0.0;
    for (std::uint32_t k = 0; k < n_groups; ++k) {
        t_acc += b[k] * b[k] + pvar[k];
        hv_acc += hsum[k] * pvar[k];
    }
    // EM for tau2 (ML type: over all n_groups).
    tau2 = t_acc / static_cast<double>(n_groups);
    return hv_acc;
}

void RandomEffects::update(std::span<const double> scores, std::span<const double> y,
                           std::span<const double> sample_weight, int n_em) {
    if (mode == Mode::Off) {
        return;
    }
    const std::size_t n = y.size();
    const bool has_w = !sample_weight.empty();
    for (int it = 0; it < n_em; ++it) {
        if (!(tau2 > 0.0)) {
            std::fill(b.begin(), b.end(), 0.0);
            lambda = std::numeric_limits<double>::infinity();
            return;
        }
        std::fill(gsum.begin(), gsum.end(), 0.0);
        std::fill(hsum.begin(), hsum.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? sample_weight[i] : 1.0;
            const std::uint32_t k = grp[i];
            const double s = scores[i] + b[k];
            if (regression) {
                gsum[k] += w * (s - y[i]);
                hsum[k] += w;
            } else {
                const double p = sigmoid(s);
                gsum[k] += w * (p - y[i]);
                hsum[k] += w * std::max(p * (1.0 - p), 1e-12);
            }
        }
        const double hv_acc = em_step();
        if (regression) {
            // EM for the row noise: E sum w (y - F - b)^2 = sum w (y - F - b_hat)^2 + sum H_k v_k.
            double ss = 0.0;
            double wt = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double w = has_w ? sample_weight[i] : 1.0;
                const double e = y[i] - scores[i] - b[grp[i]];
                ss += w * e * e;
                wt += w;
            }
            // phi is the noise of a unit weight (Var e_i = phi / w_i): E sum w e^2 = n phi.
            phi = (ss + hv_acc + prior_ss) / static_cast<double>(n + 1U);
            (void)wt;
        }
        lambda = (tau2 > 0.0) ? phi / tau2 : std::numeric_limits<double>::infinity();
    }
    if (orth && tau2 > 0.0) {
        // b <- b - beta d_g, d_g = Fbar_g - Fbar, beta = sum H_g b_g d_g / sum H_g d_g^2.
        std::vector<double>& fbar = gsum; // reused scratch: per-group weighted sum of F
        std::vector<double> wsum(n_groups, 0.0);
        std::fill(fbar.begin(), fbar.end(), 0.0);
        double ftot = 0.0;
        double wtot = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? sample_weight[i] : 1.0;
            fbar[grp[i]] += w * scores[i];
            wsum[grp[i]] += w;
            ftot += w * scores[i];
            wtot += w;
        }
        const double fm = ftot / wtot;
        double num = 0.0;
        double den = 0.0;
        for (std::uint32_t k = 0; k < n_groups; ++k) {
            if (wsum[k] > 0.0) {
                const double d = fbar[k] / wsum[k] - fm;
                fbar[k] = d;
                num += hsum[k] * b[k] * d;
                den += hsum[k] * d * d;
            } else {
                fbar[k] = 0.0;
            }
        }
        orth_beta = (den > 0.0) ? num / den : 0.0;
        for (std::uint32_t k = 0; k < n_groups; ++k) {
            b[k] -= orth_beta * fbar[k];
        }
    }
}

void RandomEffects::log_round(int round) const {
    const char* path = std::getenv("MITER_EXP_GT_M5_LOG"); // NOLINT(concurrency-mt-unsafe)
    if (path == nullptr || *path == '\0' || mode == Mode::Off) {
        return;
    }
    std::FILE* fh = std::fopen(path, "a"); // NOLINT(cppcoreguidelines-owning-memory)
    if (fh == nullptr) {
        return;
    }
    double ab = 0.0;
    for (const double v : b) {
        ab += std::abs(v);
    }
    ab /= std::max<double>(1.0, static_cast<double>(b.size()));
    std::fprintf(fh, "%d %.6g %.6g %.6g %.6g %.6g %ld %ld\n", round, tau2, phi, lambda, ab,
                 orth_beta, schur_ok, schur_fail);
    std::fclose(fh);
}

double RandomEffects::split_share(std::uint32_t k) const noexcept {
    if (mode != Mode::Whiten || !std::isfinite(lambda)) {
        return 1.0;
    }
    return 1.0 / (1.0 + std::sqrt(shrink(k)));
}

void RandomEffects::offset_scores(std::span<const double> scores, std::vector<double>& out) const {
    const std::size_t n = scores.size();
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t k = grp[i];
        out[i] = scores[i] + b[k] * split_share(k);
    }
}

void McRandomEffects::init(const Config& cfg, std::span<const std::uint32_t> groups,
                           std::uint32_t n_grp, std::span<const double> scores,
                           std::span<const double> y, std::span<const double> sample_weight,
                           std::size_t k_classes, std::span<const double> covariates,
                           std::size_t q) {
    n = y.size();
    cls.assign(k_classes, RandomEffects{});
    // Each class starts from the binary moments of its one-vs-rest indicator at the softmax
    // probabilities of the initial scores (logit p_k, so sigmoid gives p_k back).
    std::vector<double> sk(n);
    std::vector<double> yk(n);
    std::vector<double> p(k_classes);
    for (std::size_t k = 0; k < k_classes; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            double mx = -std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < k_classes; ++c) {
                mx = std::max(mx, scores[c * n + i]);
            }
            double z = 0.0;
            for (std::size_t c = 0; c < k_classes; ++c) {
                p[c] = std::exp(scores[c * n + i] - mx);
                z += p[c];
            }
            const double pk = std::clamp(p[k] / z, 1e-12, 1.0 - 1e-12);
            sk[i] = std::log(pk / (1.0 - pk));
            yk[i] = (static_cast<std::size_t>(y[i]) == k) ? 1.0 : 0.0;
        }
        RandomEffects& r = cls[k];
        r.init(cfg.mode == Mode::Off ? Mode::Off : Mode::Offset, false, groups, n_grp, sk, yk,
               sample_weight);
        r.cre = cfg.cre;
        if (r.cre) {
            r.set_covariates(covariates, q);
        }
    }
    share_tau2();
}

void McRandomEffects::update(std::span<const double> scores, std::span<const double> y,
                             std::span<const double> sample_weight, int n_em) {
    if (!active()) {
        return;
    }
    const std::size_t K = cls.size();
    const bool has_w = !sample_weight.empty();
    const std::uint32_t* grp = cls.front().grp;
    std::vector<double> p(K);
    for (int it = 0; it < n_em; ++it) {
        for (RandomEffects& r : cls) {
            std::fill(r.gsum.begin(), r.gsum.end(), 0.0);
            std::fill(r.hsum.begin(), r.hsum.end(), 0.0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? sample_weight[i] : 1.0;
            const std::uint32_t g = grp[i];
            double mx = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
                p[k] = scores[k * n + i] + cls[k].b[g];
                mx = std::max(mx, p[k]);
            }
            double z = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                p[k] = std::exp(p[k] - mx);
                z += p[k];
            }
            const auto yi = static_cast<std::size_t>(y[i]);
            for (std::size_t k = 0; k < K; ++k) {
                const double pk = p[k] / z;
                cls[k].gsum[g] += w * (pk - (yi == k ? 1.0 : 0.0));
                cls[k].hsum[g] += w * std::max(pk * (1.0 - pk), 1e-12);
            }
        }
        bool any_active = false;
        for (RandomEffects& r : cls) {
            if (!(r.tau2 > 0.0)) {
                std::fill(r.b.begin(), r.b.end(), 0.0);
                r.lambda = std::numeric_limits<double>::infinity();
                r.step.assign(r.n_groups, 0.0);
                continue;
            }
            r.newton_step(r.step);
            any_active = true;
        }
        if (any_active) {
            backtrack_softmax(scores, y, sample_weight);
        }
        for (RandomEffects& r : cls) {
            if (r.tau2 > 0.0) {
                (void)r.em_finish();
            }
        }
        share_tau2();
    }
}

void McRandomEffects::backtrack_softmax(std::span<const double> scores, std::span<const double> y,
                                        std::span<const double> sample_weight) {
    // As RandomEffects::backtrack_logloss, for the softmax: the per-class Newton steps of group g
    // (diagonal hessian) are halved together until the group's penalised softmax loss
    // sum_i w (lse(F_i + b_g) - (F_iy + b_gy)) + sum_k lambda_k b_gk^2 / 2 does not increase. A
    // class absent from a group has p ~ 0 there, so its diagonal hessian is ~0 and the full step
    // overshoots without bound (ghanas, 6 of 29 day-eras of one class: tau2 ~ 1e23).
    const std::size_t K = cls.size();
    const std::uint32_t G = cls.front().n_groups;
    const std::uint32_t* grp = cls.front().grp;
    const bool has_w = !sample_weight.empty();
    std::vector<double> bb(static_cast<std::size_t>(G) * K);
    std::vector<double> b0(bb.size());
    for (std::size_t k = 0; k < K; ++k) {
        for (std::uint32_t g = 0; g < G; ++g) {
            b0[g * K + k] = cls[k].b[g];
            bb[g * K + k] = cls[k].b[g] + cls[k].step[g];
        }
    }
    std::vector<double> s(K);
    const auto objective = [&](const std::vector<double>& bv, std::vector<double>& out) {
        out.assign(G, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double w = has_w ? sample_weight[i] : 1.0;
            const std::uint32_t g = grp[i];
            double mx = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
                s[k] = scores[k * n + i] + bv[g * K + k];
                mx = std::max(mx, s[k]);
            }
            double z = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                z += std::exp(s[k] - mx);
            }
            out[g] += w * (mx + std::log(z) - s[static_cast<std::size_t>(y[i])]);
        }
        for (std::uint32_t g = 0; g < G; ++g) {
            for (std::size_t k = 0; k < K; ++k) {
                const double v = bv[g * K + k];
                if (std::isfinite(cls[k].lambda)) {
                    out[g] += 0.5 * cls[k].lambda * v * v;
                }
            }
        }
    };
    std::vector<double> j0;
    std::vector<double> j1;
    objective(b0, j0);
    constexpr int kMaxHalve = 60;
    for (int it = 0; it <= kMaxHalve; ++it) {
        objective(bb, j1);
        bool any = false;
        for (std::uint32_t g = 0; g < G; ++g) {
            if (!(j1[g] <= j0[g])) {
                any = true;
                for (std::size_t k = 0; k < K; ++k) {
                    double& st = cls[k].step[g];
                    st *= 0.5;
                    bb[g * K + k] = (it == kMaxHalve) ? b0[g * K + k] : b0[g * K + k] + st;
                }
            }
        }
        if (!any) {
            break;
        }
    }
    for (std::size_t k = 0; k < K; ++k) {
        for (std::uint32_t g = 0; g < G; ++g) {
            cls[k].b[g] = bb[g * K + k];
        }
    }
}

void McRandomEffects::share_tau2() {
    // Softmax is invariant to a shift common to the classes, so only the contrasts of b_g are
    // identified. Independent per-class variances would let EM make any class the reference
    // (its tau2 -> 0); one exchangeable prior N(0, tau2 I) over the classes keeps the posterior
    // mode the centred (minimum-norm) representation and tau2 the variance of those contrasts.
    double t = 0.0;
    for (const RandomEffects& r : cls) {
        t += r.tau2;
    }
    t /= static_cast<double>(cls.size());
    for (RandomEffects& r : cls) {
        r.tau2 = t;
        r.lambda = (t > 0.0) ? r.phi / t : std::numeric_limits<double>::infinity();
    }
}

void McRandomEffects::offset_scores(std::span<const double> scores,
                                    std::vector<double>& out) const {
    out.resize(scores.size());
    const std::uint32_t* grp = cls.front().grp;
    for (std::size_t k = 0; k < cls.size(); ++k) {
        const double* b = cls[k].b.data();
        for (std::size_t i = 0; i < n; ++i) {
            out[k * n + i] = scores[k * n + i] + b[grp[i]];
        }
    }
}

bool schur_leaf_values(const RandomEffects& re, const std::uint8_t* leaf_ids,
                       const std::uint32_t* rows, std::size_t n_pos, const float* g, const float* h,
                       std::size_t n_leaves, double lam, double* w_out) {
    const std::size_t n_rows = n_pos;
    const auto grp_of = [&](std::size_t t) { return re.grp[rows != nullptr ? rows[t] : t]; };
    const auto leaf_of = [&](std::size_t t) -> std::uint32_t { return leaf_ids[t]; };
    if (!(re.tau2 > 0.0) || !std::isfinite(re.lambda) || n_leaves == 0U) {
        return false;
    }
    const std::size_t L = n_leaves;
    std::vector<double> S(L * L, 0.0);
    std::vector<double> rhs(L, 0.0);
    // Rows by group: group -> (leaf -> h) accumulated through a touched list.
    const std::uint32_t K = re.n_groups;
    std::vector<std::uint32_t> start(static_cast<std::size_t>(K) + 1U, 0U);
    for (std::size_t i = 0; i < n_rows; ++i) {
        if (leaf_of(i) < L) {
            ++start[grp_of(i) + 1U];
        }
    }
    for (std::uint32_t k = 0; k < K; ++k) {
        start[k + 1U] += start[k];
    }
    std::vector<std::uint32_t> order(start[K]);
    {
        std::vector<std::uint32_t> cur(start.begin(), start.end() - 1);
        for (std::size_t i = 0; i < n_rows; ++i) {
            if (leaf_of(i) < L) {
                order[cur[grp_of(i)]++] = static_cast<std::uint32_t>(i);
            }
        }
    }
    std::vector<double> hl(L, 0.0);
    std::vector<std::uint32_t> touched;
    touched.reserve(L);
    // The tree's gradients are at F + b * share; the joint step needs them at F + b (the profiled
    // gradient): g* = g + h b (1 - share), first order (exact for squared loss).
    for (std::size_t i = 0; i < n_rows; ++i) {
        const std::uint32_t l = leaf_of(i);
        if (l < L) {
            const std::uint32_t k = grp_of(i);
            const double hi = static_cast<double>(h[i]);
            S[l * L + l] += hi;
            rhs[l] += static_cast<double>(g[i]) + hi * re.b[k] * (1.0 - re.split_share(k));
        }
    }
    std::vector<double> h_leaf(L, 0.0);
    for (std::size_t l = 0; l < L; ++l) {
        h_leaf[l] = S[l * L + l];
    }
    // Eliminating the group block: S -= h_k h_k^T / (H_k + lambda) and, when b_k is not exactly at
    // its mode given F (its own gradient G_k + lambda b_k != 0), rhs -= h_k (G_k + lambda b_k) /
    // (H_k + lambda), so this is the exact joint Newton step in (w, b).
    std::vector<std::uint8_t> mark(L, 0U);
    std::vector<double> cre_hk(re.cre ? K : 0U, 0.0);
    std::vector<double> cre_gb(re.cre ? K : 0U, 0.0);
    for (std::uint32_t k = 0; k < K; ++k) {
        double hk = 0.0;
        double gk = 0.0;
        for (std::uint32_t p = start[k]; p < start[k + 1U]; ++p) {
            const std::uint32_t i = order[p];
            const std::uint32_t l = leaf_of(i);
            if (mark[l] == 0U) {
                mark[l] = 1U;
                touched.push_back(l);
            }
            const double hi = static_cast<double>(h[i]);
            hl[l] += hi;
            hk += hi;
            gk += static_cast<double>(g[i]) + hi * re.b[k] * (1.0 - re.split_share(k));
        }
        const double inv = 1.0 / (hk + re.lambda);
        const double gb = (gk + re.lambda * re.b[k]) * inv;
        if (re.cre) {
            cre_hk[k] = hk;
            cre_gb[k] = gk + re.lambda * re.b[k];
        }
        for (const std::uint32_t a : touched) {
            rhs[a] -= hl[a] * gb;
            for (const std::uint32_t c : touched) {
                S[a * L + c] -= hl[a] * hl[c] * inv;
            }
        }
        for (const std::uint32_t a : touched) {
            hl[a] = 0.0;
            mark[a] = 0U;
        }
        touched.clear();
    }
    if (re.cre && re.xq > 0U) {
        // b under X^T b = 0: the KKT system in (w, db, mu), db and mu eliminated, gives
        //   (S + B C^-1 B^T) w = -(rhs + B C^-1 e),  B = A W^-1 X (L x q), C = X^T W^-1 X,
        //   e = X^T W^-1 (G_b + lambda b),  W = diag(H_k + lambda), A_lk = h of group k in leaf l:
        // leaf directions that are linear in the groups' covariates get back the curvature the
        // free group block took (b cannot move along them).
        const std::size_t q = re.xq;
        std::vector<double> B(L * q, 0.0);
        std::vector<double> C(q * q, 0.0);
        std::vector<double> e(q, 0.0);
        for (std::uint32_t k = 0; k < K; ++k) {
            const double* x = re.xbar.data() + static_cast<std::size_t>(k) * q;
            const double inv = 1.0 / (cre_hk[k] + re.lambda);
            const double cb = cre_gb[k];
            for (std::size_t i = 0; i < q; ++i) {
                e[i] += x[i] * cb * inv;
                for (std::size_t j = 0; j <= i; ++j) {
                    C[i * q + j] += x[i] * x[j] * inv;
                }
            }
            for (std::uint32_t p = start[k]; p < start[k + 1U]; ++p) {
                const std::uint32_t i = order[p];
                const double hi = static_cast<double>(h[i]) * inv;
                double* Bl = B.data() + static_cast<std::size_t>(leaf_of(i)) * q;
                for (std::size_t j = 0; j < q; ++j) {
                    Bl[j] += hi * x[j];
                }
            }
        }
        chol_jitter(C, q);
        // M = C^-1 B^T column by column (each leaf), then S += B M, rhs += B C^-1 e.
        chol_solve(C, q, e.data());
        std::vector<double> m(q);
        for (std::size_t c = 0; c < L; ++c) {
            for (std::size_t j = 0; j < q; ++j) {
                m[j] = B[c * q + j];
            }
            chol_solve(C, q, m.data());
            for (std::size_t a = 0; a < L; ++a) {
                double v = 0.0;
                for (std::size_t j = 0; j < q; ++j) {
                    v += B[a * q + j] * m[j];
                }
                S[a * L + c] += v;
            }
        }
        for (std::size_t a = 0; a < L; ++a) {
            double v = 0.0;
            for (std::size_t j = 0; j < q; ++j) {
                v += B[a * q + j] * e[j];
            }
            rhs[a] += v;
        }
    }
    // lambda_l2 keeps its plain-Newton ratio to the leaf's curvature: the plain value
    // -G / (H + lam) shrinks by H / (H + lam), and so does each leaf here (lam S_ll / H_l), which
    // keeps the shrinkage scale-free when the group block takes most of a leaf's curvature.
    for (std::size_t l = 0; l < L; ++l) {
        if (h_leaf[l] > 0.0) {
            S[l * L + l] += lam * S[l * L + l] / h_leaf[l];
        }
    }
    // Cholesky (S is symmetric positive semi-definite; lam > 0 or a leaf's rows outside one group
    // make it definite). Empty leaves (zero row and column) get w = 0.
    std::vector<std::uint8_t> live(L, 1U);
    for (std::size_t l = 0; l < L; ++l) {
        if (!(S[l * L + l] > 0.0)) {
            live[l] = 0U;
            for (std::size_t c = 0; c < L; ++c) {
                S[l * L + c] = 0.0;
                S[c * L + l] = 0.0;
            }
            S[l * L + l] = 1.0;
            rhs[l] = 0.0;
        }
    }
    for (std::size_t j = 0; j < L; ++j) {
        double d = S[j * L + j];
        for (std::size_t k = 0; k < j; ++k) {
            d -= S[j * L + k] * S[j * L + k];
        }
        if (!(d > 1e-12 * std::max(1.0, S[j * L + j]))) {
            ++re.schur_fail;
            return false;
        }
        const double djj = std::sqrt(d);
        S[j * L + j] = djj;
        for (std::size_t i = j + 1U; i < L; ++i) {
            double v = S[i * L + j];
            for (std::size_t k = 0; k < j; ++k) {
                v -= S[i * L + k] * S[j * L + k];
            }
            S[i * L + j] = v / djj;
        }
    }
    std::vector<double> z(L, 0.0);
    for (std::size_t i = 0; i < L; ++i) {
        double v = rhs[i];
        for (std::size_t k = 0; k < i; ++k) {
            v -= S[i * L + k] * z[k];
        }
        z[i] = v / S[i * L + i];
    }
    for (std::size_t ii = L; ii-- > 0U;) {
        double v = z[ii];
        for (std::size_t k = ii + 1U; k < L; ++k) {
            v -= S[k * L + ii] * w_out[k];
        }
        w_out[ii] = v / S[ii * L + ii];
    }
    for (std::size_t l = 0; l < L; ++l) {
        w_out[l] = live[l] != 0U ? -w_out[l] : 0.0;
    }
    ++re.schur_ok;
    return true;
}

} // namespace miter::exp_re
