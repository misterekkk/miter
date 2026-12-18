#pragma once

// MITER_EXP_V41 (v41_sbx research switches, off by default; unset = V4 bit for bit). A comma list:
//   rawlog   RELAY RAW's depth probe keeps probing past its first failed level (up to cap) and logs,
//            per level j >= 1, the interaction test of the level's split with the levels above it
//            (diagnostic only: k unchanged).
//   l10k     L10's inner fits grow the outer fit's RELAY RAW depth (python/miter/_l10.py passes it
//            through MITER_V41_RAWK) instead of selecting their own on half the rows.
//   ti=X     the BRD leaf posterior's interaction variances tau_int^2 (every level) times X (0: the
//            leaves of a deep tree are additive in its levels: root + one main effect per level).
// Helpers: the interaction (no-three-way-association) likelihood-ratio test of a parents x 2 sides
// x K classes table (IPF fit of the [PS][PC][SC] log-linear model) and the Gaussian interaction
// test of a parents x 2 sides layout (one common side shift vs a shift per parent).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/exp_lookelsewhere.hpp"

namespace miter::exp_v41 {

struct Cfg {
    bool on = false;
    bool rawlog = false;
    double ti = 1.0;
    bool ti_set = false;
    bool l10k = false;
    bool mckp = false;   // MCR6 trees: keep the prefix of levels with the largest cumulative net evidence
    bool mckl = false;
    bool mckpe = false;  // mckp on the per-level net evidence pooled over trees (running mean, weight lr)   // + MCR6 trees stop growing after kLookahead levels without a new best cumulative evidence
    bool bn = false;     // Gemini's binnoise (notes/gemini_v4/DESIGN.md module 3.2), ported as a reference
    double bn_c = 20.0;  // bnc=X: its amplitude numerator c0
    double bn_tau = 2.0; // bnt=X: its fade time scale (in units of 1/lr rounds)
};

inline Cfg parse() {
    Cfg c;
    const char* v = std::getenv("MITER_EXP_V41"); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0' || std::string(v) == "0") {
        return c;
    }
    c.on = true;
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        if (tok == "rawlog") {
            c.rawlog = true;
        } else if (tok == "l10k") {
            c.l10k = true;
        } else if (tok == "mckp") {
            c.mckp = true;
        } else if (tok == "mckpe") {
            c.mckp = true;
            c.mckpe = true;
        } else if (tok == "mckl") {
            c.mckp = true;
            c.mckl = true;
        } else if (tok == "bn") {
            c.bn = true;
        } else if (tok.rfind("bnc=", 0) == 0) {
            c.bn = true;
            c.bn_c = std::stod(tok.substr(4));
        } else if (tok.rfind("bnt=", 0) == 0) {
            c.bn = true;
            c.bn_tau = std::stod(tok.substr(4));
        } else if (tok.rfind("ti=", 0) == 0) {
            c.ti = std::stod(tok.substr(3));
            c.ti_set = true;
        } else if (!tok.empty()) {
            throw std::invalid_argument("MITER_EXP_V41: unknown token " + tok);
        }
        pos = end + 1U;
    }
    return c;
}

inline const Cfg& cfg() {
    static const Cfg c = parse();
    return c;
}

/// Interaction test result: G2 (or the scaled interaction SS), its df and u = -ln p (chi-square).
struct Inter {
    double stat = 0.0;
    double df = 0.0;
    double u = 0.0;
    std::size_t parents = 0U; // parents with both sides occupied
};

/// No-three-way-interaction LR test on counts t[(p * 2 + s) * K + k] (P parents, 2 sides, K
/// classes): IPF fit of [PS][PC][SC], G2 = 2 sum n ln(n / m), df = (P' - 1)(K' - 1) over the
/// parents with both sides occupied (P') and the classes present (K').
inline Inter threeway(const std::vector<double>& t, std::size_t P, std::size_t K) {
    Inter r;
    std::vector<std::size_t> keep;
    for (std::size_t p = 0; p < P; ++p) {
        double a = 0.0;
        double b = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            a += t[(p * 2U) * K + k];
            b += t[(p * 2U + 1U) * K + k];
        }
        if (a > 0.0 && b > 0.0) {
            keep.push_back(p);
        }
    }
    const std::size_t Pk = keep.size();
    r.parents = Pk;
    std::vector<char> kpres(K, 0);
    for (const std::size_t p : keep) {
        for (std::size_t s = 0; s < 2U; ++s) {
            for (std::size_t k = 0; k < K; ++k) {
                if (t[(p * 2U + s) * K + k] > 0.0) {
                    kpres[k] = 1;
                }
            }
        }
    }
    std::size_t Kp = 0U;
    for (const char c : kpres) {
        Kp += (c != 0) ? 1U : 0U;
    }
    if (Pk < 2U || Kp < 2U) {
        return r;
    }
    // Compact table n[(q * 2 + s) * K + k], q over kept parents.
    std::vector<double> n(Pk * 2U * K);
    for (std::size_t q = 0; q < Pk; ++q) {
        for (std::size_t s = 0; s < 2U; ++s) {
            for (std::size_t k = 0; k < K; ++k) {
                n[(q * 2U + s) * K + k] = t[(keep[q] * 2U + s) * K + k];
            }
        }
    }
    std::vector<double> m(n.size(), 1.0);
    std::vector<double> ps(Pk * 2U);
    std::vector<double> pc(Pk * K);
    std::vector<double> sc(2U * K);
    for (std::size_t q = 0; q < Pk; ++q) {
        for (std::size_t s = 0; s < 2U; ++s) {
            for (std::size_t k = 0; k < K; ++k) {
                const double v = n[(q * 2U + s) * K + k];
                ps[q * 2U + s] += v;
                pc[q * K + k] += v;
                sc[s * K + k] += v;
            }
        }
    }
    for (int it = 0; it < 500; ++it) {
        double dmax = 0.0;
        // PS margins
        for (std::size_t q = 0; q < Pk; ++q) {
            for (std::size_t s = 0; s < 2U; ++s) {
                double cur = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    cur += m[(q * 2U + s) * K + k];
                }
                const double f = (cur > 0.0) ? ps[q * 2U + s] / cur : 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    m[(q * 2U + s) * K + k] *= f;
                }
            }
        }
        // PC margins
        for (std::size_t q = 0; q < Pk; ++q) {
            for (std::size_t k = 0; k < K; ++k) {
                const double cur = m[(q * 2U) * K + k] + m[(q * 2U + 1U) * K + k];
                const double f = (cur > 0.0) ? pc[q * K + k] / cur : 0.0;
                m[(q * 2U) * K + k] *= f;
                m[(q * 2U + 1U) * K + k] *= f;
            }
        }
        // SC margins (and the convergence check on them)
        for (std::size_t s = 0; s < 2U; ++s) {
            for (std::size_t k = 0; k < K; ++k) {
                double cur = 0.0;
                for (std::size_t q = 0; q < Pk; ++q) {
                    cur += m[(q * 2U + s) * K + k];
                }
                dmax = std::max(dmax, std::fabs(cur - sc[s * K + k]));
                const double f = (cur > 0.0) ? sc[s * K + k] / cur : 0.0;
                for (std::size_t q = 0; q < Pk; ++q) {
                    m[(q * 2U + s) * K + k] *= f;
                }
            }
        }
        if (dmax < 1e-9) {
            break;
        }
    }
    double G2 = 0.0;
    for (std::size_t i = 0; i < n.size(); ++i) {
        if (n[i] > 0.0 && m[i] > 0.0) {
            G2 += n[i] * std::log(n[i] / m[i]);
        }
    }
    r.stat = std::max(2.0 * G2, 0.0);
    r.df = static_cast<double>((Pk - 1U) * (Kp - 1U));
    r.u = -exp_a1::log_chi2_sf(r.df, r.stat);
    return r;
}

/// Gaussian interaction test: per (parent, side) count c, sum s1, sum of squares s2 of y. One
/// common side shift (parent intercepts + b) vs a shift per parent: interaction SS = sum_p c_p^2 /
/// d_p - (sum c_p)^2 / sum d_p, c_p = n_R (ybar_R - ybar_p), d_p = n_L n_R / n_p; scaled by the
/// within-cell variance; chi-square with P' - 1 df.
inline Inter gauss(const std::vector<double>& c, const std::vector<double>& s1,
                   const std::vector<double>& s2, std::size_t P) {
    Inter r;
    double sc = 0.0;
    double sd = 0.0;
    double scd = 0.0;
    double within = 0.0;
    double nw = 0.0;
    std::size_t Pk = 0U;
    for (std::size_t p = 0; p < P; ++p) {
        for (std::size_t s = 0; s < 2U; ++s) {
            const double cc = c[p * 2U + s];
            if (cc > 0.0) {
                within += s2[p * 2U + s] - s1[p * 2U + s] * s1[p * 2U + s] / cc;
                nw += cc - 1.0;
            }
        }
        const double nl = c[p * 2U];
        const double nr = c[p * 2U + 1U];
        if (!(nl > 0.0 && nr > 0.0)) {
            continue;
        }
        ++Pk;
        const double np = nl + nr;
        const double yp = (s1[p * 2U] + s1[p * 2U + 1U]) / np;
        const double cp = s1[p * 2U + 1U] - nr * yp;
        const double dp = nl * nr / np;
        sc += cp;
        sd += dp;
        scd += cp * cp / dp;
    }
    r.parents = Pk;
    if (Pk < 2U || !(sd > 0.0) || !(nw > 0.0)) {
        return r;
    }
    const double var = std::max(within / nw, 1e-300);
    r.stat = std::max(scd - sc * sc / sd, 0.0) / var;
    r.df = static_cast<double>(Pk - 1U);
    r.u = -exp_a1::log_chi2_sf(r.df, r.stat);
    return r;
}

} // namespace miter::exp_v41
