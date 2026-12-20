#pragma once

// MITER_EXP_MCR6 (research switch, off by default; notes/astra_fix_r6/SPEC_CPP.md "Multiclass
// MC_R6_damp", notes/port_v4/MC_PORT.md): the R6 multiclass engine MC_R6_damp as pure functions.
// The booster (booster.cpp, the shared multiclass loop) and the stacked grower (symmetric_tree.cpp,
// MITER_EXP_MC=shex) supply the data; nothing here reads engine state.
//
// One tree per round for all K classes. Per tree: a split basis V (K x C, columns orthonormal and
// orthogonal to 1) from the residual covariance and a feature sketch (sample_basis, B3 / F3 / xmp),
// the grower runs on C projected channels g = (P - Y) V, h = P V^2 - (P V)^2 (stacked, one block
// per channel), and the leaves are estimated in class coordinates: per-class variance components of
// the kept levels (raw_class_components, pooled by pool_tau), a per-class Gaussian tree posterior
// (exp_brd::tree_posterior) and an exact coupled softmax MAP per leaf with the population prior
// I_pi and the B6 damping kappa I_l (solve_map_coupled).
//
// Tokens (comma list; "all" = every element below):
//   fisher  A_FISHER_PROP depth: one depth D per fit from the constant-prediction gradients
//           (exp_mcr6_depth.hpp); off: the estimator's max_depth (or the symmetric default).
//   f3      F3 streamed BLAKE2b CountSketch of the features (64 buckets); off: the R5 sketch
//   (column
//           stride above 64 columns).
//   b3      B3 basis fix: trace-normalized prior, eigensystem of the MP excess, no reserved MP
//   column. ipi     coupled population prior I_pi = diag(pi) - pi pi^T in the leaf MAP (Gaussian
//   pass in mode
//           none); off: no I_pi, the per-class pass adds the exact one-observation unit prior.
//   freeze  freeze_fix: hierarchical multinomial phi (hier_class_phi) and tau_bar >= 0 (pool_tau);
//           off: the per-class eb_var phi and the signed tau_bar.
//   xmp     x_mp_aug C rule (R6): the rotation is drawn also when C = K - 1; off: V = Helmert (R5).
//   damp    overshoot damping: Q_extra += kappa I_l, kappa from the previous trees' realized vs
//           predicted gain (EMA .7 / .3).
//   b6      B6 damping fix: kappa decays (x .7) when a tree's predicted gain is unusable (needs
//   damp).
// Any token turns the engine on (MITER_EXP_MCR6=on: the engine with every element off).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/det_math.hpp"
#include "core/exp_brd.hpp"
#include "core/exp_fast.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/exp_stat_hp.hpp"
#include "core/exp_noise.hpp"
#include "core/exp_v41.hpp"
#include "core/simd_math.hpp"

namespace miter::exp_mcr6 {

struct Config {
    bool on = false;
    bool fisher = false;
    bool f3 = false;
    bool b3 = false;
    bool ipi = false;
    bool freeze = false;
    bool xmp = false;
    bool damp = false;
    bool b6 = false;
    // orthev (research token outside "all"; V4 audit #12): the orthogonal-complement check adds its
    // log Bayes factor to the level's posterior odds, q / (q + (1 - q) e^-lbf), instead of
    // 1 - (1 - q)(1 - sbb(u, 1)), whose sbb(u, 1) >= 1/2 floored every level at 1/2 when C < K - 1.
    bool orthev = false;
    // v41_sbx research tokens (outside "all"; unset = V4):
    // dlog: the depth probe logs more per level and keeps probing past its first failed level
    // (diagnostic only, D unchanged; exp_mcr6_depth.hpp DepthOpts).
    bool dlog = false;
    // v41 dint / dintc: depth from the interaction tests (exp_mcr6_depth.hpp DepthOpts::inter)
    int dint = 0;
    // v41 dgem / dloo: Occam gate on the depth probe's levels (DepthOpts::occam)
    int occam = 0;
    std::size_t occam_from = 0U;
    // v41_critique prototypes (off by default):
    // stage: functional-ANOVA progressive depth escalation (1 -> 2 -> 4 -> ... -> D_cap).
    bool stage = false;
    // cmin2: enforce C >= min(K - 1, 2) projected channels (fixes K = 3 C = 1 lock).
    bool cmin2 = false;
};

inline Config parse_config(const char* v) {
    Config c;
    if (v == nullptr || *v == '\0' || std::strcmp(v, "0") == 0) {
        return c;
    }
    c.on = true;
    const std::string s(v);
    std::size_t pos = 0U;
    while (pos <= s.size()) {
        const std::size_t end = std::min(s.find(',', pos), s.size());
        const std::string tok = s.substr(pos, end - pos);
        if (tok == "on") {
        } else if (tok == "fisher") {
            c.fisher = true;
        } else if (tok == "f3") {
            c.f3 = true;
        } else if (tok == "b3") {
            c.b3 = true;
        } else if (tok == "ipi") {
            c.ipi = true;
        } else if (tok == "freeze") {
            c.freeze = true;
        } else if (tok == "xmp") {
            c.xmp = true;
        } else if (tok == "damp") {
            c.damp = true;
        } else if (tok == "b6") {
            c.b6 = true;
        } else if (tok == "orthev") {
            c.orthev = true;
        } else if (tok == "dlog") {
            c.dlog = true;
        } else if (tok == "dgem") {
            c.occam = 1;
        } else if (tok == "dloo") {
            c.occam = 2;
        } else if (tok == "dgem2") {
            c.occam = 1;
            c.occam_from = 2U;
        } else if (tok == "dloo2") {
            c.occam = 2;
            c.occam_from = 2U;
        } else if (tok == "dint") {
            c.dint = 1;
        } else if (tok == "dintc") {
            c.dint = 2;
        } else if (tok == "stage") {
            c.stage = true;
        } else if (tok == "cmin2") {
            c.cmin2 = true;
        } else if (tok == "all") {
            c.fisher = c.f3 = c.b3 = c.ipi = c.freeze = c.xmp = c.damp = c.b6 = true;
        } else {
            throw std::invalid_argument("MITER_EXP_MCR6: expected 0, all or a comma list of on, "
                                        "fisher, f3, b3, ipi, freeze, xmp, damp, b6, orthev, dlog, dint, dintc, stage, cmin2, got " +
                                        s);
        }
        pos = end + 1U;
    }
    if (c.b6 && !c.damp) {
        throw std::invalid_argument("MITER_EXP_MCR6: b6 needs damp");
    }
    return c;
}

inline Config config_from_env() {
    return parse_config(std::getenv("MITER_EXP_MCR6")); // NOLINT(concurrency-mt-unsafe)
}

// ---------------------------------------------------------------------------------------------
// Small dense linear algebra (row-major, n <= 64).

/// Symmetric eigen-decomposition by cyclic Jacobi: ascending eigenvalues w, eigenvectors as the
/// columns of V (V[i * n + j]); each eigenvector's largest absolute coordinate made positive.
inline void eigh(std::size_t n, std::vector<double> A, std::vector<double>& w,
                 std::vector<double>& V) {
    V.assign(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        V[i * n + i] = 1.0;
    }
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        double tot = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            tot += A[i * n + i] * A[i * n + i];
            for (std::size_t j = i + 1U; j < n; ++j) {
                off += A[i * n + j] * A[i * n + j];
            }
        }
        if (!(off > 1e-30 * (tot + off)) || !(off > 1e-300)) {
            break;
        }
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1U; q < n; ++q) {
                const double apq = A[p * n + q];
                if (apq == 0.0) {
                    continue;
                }
                const double theta = (A[q * n + q] - A[p * n + p]) / (2.0 * apq);
                const double t = ((theta >= 0.0) ? 1.0 : -1.0) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (std::size_t r = 0; r < n; ++r) {
                    const double arp = A[r * n + p];
                    const double arq = A[r * n + q];
                    A[r * n + p] = c * arp - s * arq;
                    A[r * n + q] = s * arp + c * arq;
                }
                for (std::size_t r = 0; r < n; ++r) {
                    const double apr = A[p * n + r];
                    const double aqr = A[q * n + r];
                    A[p * n + r] = c * apr - s * aqr;
                    A[q * n + r] = s * apr + c * aqr;
                }
                for (std::size_t r = 0; r < n; ++r) {
                    const double vrp = V[r * n + p];
                    const double vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<std::size_t> ord(n);
    for (std::size_t i = 0; i < n; ++i) {
        ord[i] = i;
    }
    std::stable_sort(ord.begin(), ord.end(),
                     [&](std::size_t a, std::size_t b) { return A[a * n + a] < A[b * n + b]; });
    w.assign(n, 0.0);
    std::vector<double> Vs(n * n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        w[j] = A[ord[j] * n + ord[j]];
        std::size_t am = 0U;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::fabs(V[i * n + ord[j]]) > std::fabs(V[am * n + ord[j]])) {
                am = i;
            }
        }
        const double sg = (V[am * n + ord[j]] < 0.0) ? -1.0 : 1.0;
        for (std::size_t i = 0; i < n; ++i) {
            Vs[i * n + j] = sg * V[i * n + ord[j]];
        }
    }
    V.swap(Vs);
}

/// Reduced Householder QR of the m x c matrix M: Q (m x min(m, c), orthonormal columns; columns of
/// a rank-deficient M are completed by the reflections, as LAPACK's).
inline std::vector<double> qr_q(std::size_t m, std::size_t c, const std::vector<double>& M) {
    const std::size_t r = std::min(m, c);
    std::vector<double> A(M);
    std::vector<std::vector<double>> vs;
    for (std::size_t j = 0; j < r; ++j) {
        std::vector<double> v(m, 0.0);
        double nrm = 0.0;
        for (std::size_t i = j; i < m; ++i) {
            v[i] = A[i * c + j];
            nrm += v[i] * v[i];
        }
        nrm = std::sqrt(nrm);
        if (nrm > 0.0) {
            const double alpha = (v[j] > 0.0) ? -nrm : nrm;
            v[j] -= alpha;
            double vn = 0.0;
            for (std::size_t i = j; i < m; ++i) {
                vn += v[i] * v[i];
            }
            if (vn > 0.0) {
                const double inv = 1.0 / std::sqrt(vn);
                for (std::size_t i = j; i < m; ++i) {
                    v[i] *= inv;
                }
                for (std::size_t k = j; k < c; ++k) {
                    double d = 0.0;
                    for (std::size_t i = j; i < m; ++i) {
                        d += v[i] * A[i * c + k];
                    }
                    for (std::size_t i = j; i < m; ++i) {
                        A[i * c + k] -= 2.0 * d * v[i];
                    }
                }
            } else {
                std::fill(v.begin(), v.end(), 0.0);
            }
        }
        vs.push_back(std::move(v));
    }
    std::vector<double> Q(m * r, 0.0);
    for (std::size_t j = 0; j < r; ++j) {
        Q[j * r + j] = 1.0;
    }
    for (std::size_t jj = r; jj-- > 0;) {
        const std::vector<double>& v = vs[jj];
        for (std::size_t k = 0; k < r; ++k) {
            double d = 0.0;
            for (std::size_t i = jj; i < m; ++i) {
                d += v[i] * Q[i * r + k];
            }
            for (std::size_t i = jj; i < m; ++i) {
                Q[i * r + k] -= 2.0 * d * v[i];
            }
        }
    }
    return Q;
}

/// Solves A x = b (n x n, row-major) by Gaussian elimination with partial pivoting; false on a
/// zero or non-finite pivot (numpy's LinAlgError).
inline bool solve(std::size_t n, std::vector<double> A, std::vector<double>& b) {
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t p = k;
        for (std::size_t i = k + 1U; i < n; ++i) {
            if (std::fabs(A[i * n + k]) > std::fabs(A[p * n + k])) {
                p = i;
            }
        }
        if (!(std::fabs(A[p * n + k]) > 0.0) || !std::isfinite(A[p * n + k])) {
            return false;
        }
        if (p != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(A[k * n + j], A[p * n + j]);
            }
            std::swap(b[k], b[p]);
        }
        const double inv = 1.0 / A[k * n + k];
        for (std::size_t i = k + 1U; i < n; ++i) {
            const double f = A[i * n + k] * inv;
            if (f == 0.0) {
                continue;
            }
            for (std::size_t j = k; j < n; ++j) {
                A[i * n + j] -= f * A[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    for (std::size_t k = n; k-- > 0;) {
        double s = b[k];
        for (std::size_t j = k + 1U; j < n; ++j) {
            s -= A[k * n + j] * b[j];
        }
        b[k] = s / A[k * n + k];
        if (!std::isfinite(b[k])) {
            return false;
        }
    }
    return true;
}

/// Thin left singular basis of the n x m column-major matrix X (column j at X[j * n]): the columns
/// with singular value > max(1e-12, rel s_max) (empty when s_max <= 1e-12). Householder-free: a
/// modified Gram-Schmidt QR (twice) then a one-sided Jacobi SVD of R. Output column-major n x r.
inline std::vector<double> left_basis(std::size_t n, std::size_t m, std::vector<double> X,
                                      double rel, std::size_t& r_out) {
    r_out = 0U;
    std::vector<double> R(m * m, 0.0);
    for (std::size_t j = 0; j < m; ++j) {
        double* xj = X.data() + j * n;
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t k = 0; k < j; ++k) {
                const double* qk = X.data() + k * n;
                double d = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    d += qk[i] * xj[i];
                }
                R[k * m + j] += d;
                for (std::size_t i = 0; i < n; ++i) {
                    xj[i] -= d * qk[i];
                }
            }
        }
        double nr = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            nr += xj[i] * xj[i];
        }
        nr = std::sqrt(nr);
        R[j * m + j] = nr;
        if (nr > 0.0) {
            for (std::size_t i = 0; i < n; ++i) {
                xj[i] /= nr;
            }
        }
    }
    // One-sided Jacobi on R's columns: R W = U_r S.
    std::vector<double> W(m * m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        W[i * m + i] = 1.0;
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        bool rot = false;
        for (std::size_t p = 0; p < m; ++p) {
            for (std::size_t q = p + 1U; q < m; ++q) {
                double a = 0.0;
                double b = 0.0;
                double g = 0.0;
                for (std::size_t i = 0; i < m; ++i) {
                    a += R[i * m + p] * R[i * m + p];
                    b += R[i * m + q] * R[i * m + q];
                    g += R[i * m + p] * R[i * m + q];
                }
                if (!(std::fabs(g) > 1e-15 * std::sqrt(a * b)) || g == 0.0) {
                    continue;
                }
                rot = true;
                const double zeta = (b - a) / (2.0 * g);
                const double t =
                    ((zeta >= 0.0) ? 1.0 : -1.0) / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = c * t;
                for (std::size_t i = 0; i < m; ++i) {
                    const double rp = R[i * m + p];
                    const double rq = R[i * m + q];
                    R[i * m + p] = c * rp - s * rq;
                    R[i * m + q] = s * rp + c * rq;
                    const double wp = W[i * m + p];
                    const double wq = W[i * m + q];
                    W[i * m + p] = c * wp - s * wq;
                    W[i * m + q] = s * wp + c * wq;
                }
            }
        }
        if (!rot) {
            break;
        }
    }
    std::vector<double> sv(m, 0.0);
    double smax = 0.0;
    for (std::size_t j = 0; j < m; ++j) {
        double s = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            s += R[i * m + j] * R[i * m + j];
        }
        sv[j] = std::sqrt(s);
        smax = std::max(smax, sv[j]);
    }
    if (!(smax > 1e-12)) {
        return {};
    }
    const double thr = std::max(1e-12, rel * smax);
    std::vector<std::size_t> keep;
    for (std::size_t j = 0; j < m; ++j) {
        if (sv[j] > thr) {
            keep.push_back(j);
        }
    }
    std::stable_sort(keep.begin(), keep.end(),
                     [&](std::size_t a, std::size_t b) { return sv[a] > sv[b]; });
    std::vector<double> U(n * keep.size(), 0.0);
    for (std::size_t c = 0; c < keep.size(); ++c) {
        const std::size_t j = keep[c];
        double* u = U.data() + c * n;
        for (std::size_t k = 0; k < m; ++k) {
            const double coef = R[k * m + j] / sv[j];
            if (coef == 0.0) {
                continue;
            }
            const double* qk = X.data() + k * n;
            for (std::size_t i = 0; i < n; ++i) {
                u[i] += coef * qk[i];
            }
        }
    }
    r_out = keep.size();
    return U;
}

/// K x (K-1) Helmert basis (row-major): column j-1 (j = 1..K-1) has j entries 1/sqrt(j(j+1)), then
/// -j/sqrt(j(j+1)), then zeros.
inline std::vector<double> helmert(std::size_t K) {
    std::vector<double> B(K * (K - 1U), 0.0);
    for (std::size_t j = 1; j < K; ++j) {
        const double s = 1.0 / std::sqrt(static_cast<double>(j) * (static_cast<double>(j) + 1.0));
        for (std::size_t i = 0; i < j; ++i) {
            B[i * (K - 1U) + (j - 1U)] = s;
        }
        B[j * (K - 1U) + (j - 1U)] = -static_cast<double>(j) * s;
    }
    return B;
}

// ---------------------------------------------------------------------------------------------
// BLAKE2b (RFC 7693), unkeyed, digest length 1..64.

inline void blake2b(const std::uint8_t* in, std::size_t len, std::uint8_t* out,
                    std::size_t outlen) {
    static constexpr std::array<std::uint64_t, 8> iv = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
    static constexpr std::uint8_t sigma[12][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};
    std::array<std::uint64_t, 8> h = iv;
    h[0] ^= 0x01010000ULL ^ static_cast<std::uint64_t>(outlen);
    const auto rotr = [](std::uint64_t x, unsigned r) { return (x >> r) | (x << (64U - r)); };
    const auto compress = [&](const std::uint8_t* blk, std::uint64_t t, bool last) {
        std::uint64_t m[16];
        for (int i = 0; i < 16; ++i) {
            std::uint64_t x = 0;
            for (int b = 7; b >= 0; --b) {
                x = (x << 8U) | blk[i * 8 + b];
            }
            m[i] = x;
        }
        std::uint64_t v[16];
        for (int i = 0; i < 8; ++i) {
            v[i] = h[static_cast<std::size_t>(i)];
            v[i + 8] = iv[static_cast<std::size_t>(i)];
        }
        v[12] ^= t;
        if (last) {
            v[14] = ~v[14];
        }
        const auto G = [&](int a, int b, int c, int d, std::uint64_t x, std::uint64_t y) {
            v[a] = v[a] + v[b] + x;
            v[d] = rotr(v[d] ^ v[a], 32U);
            v[c] = v[c] + v[d];
            v[b] = rotr(v[b] ^ v[c], 24U);
            v[a] = v[a] + v[b] + y;
            v[d] = rotr(v[d] ^ v[a], 16U);
            v[c] = v[c] + v[d];
            v[b] = rotr(v[b] ^ v[c], 63U);
        };
        for (int r = 0; r < 12; ++r) {
            const std::uint8_t* s = sigma[r];
            G(0, 4, 8, 12, m[s[0]], m[s[1]]);
            G(1, 5, 9, 13, m[s[2]], m[s[3]]);
            G(2, 6, 10, 14, m[s[4]], m[s[5]]);
            G(3, 7, 11, 15, m[s[6]], m[s[7]]);
            G(0, 5, 10, 15, m[s[8]], m[s[9]]);
            G(1, 6, 11, 12, m[s[10]], m[s[11]]);
            G(2, 7, 8, 13, m[s[12]], m[s[13]]);
            G(3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) {
            h[static_cast<std::size_t>(i)] ^= v[i] ^ v[i + 8];
        }
    };
    std::uint8_t blk[128];
    std::size_t off = 0U;
    std::uint64_t t = 0U;
    while (len - off > 128U) {
        t += 128U;
        compress(in + off, t, false);
        off += 128U;
    }
    std::memset(blk, 0, sizeof blk);
    if (len > off) {
        std::memcpy(blk, in + off, len - off);
    }
    t += static_cast<std::uint64_t>(len - off);
    compress(blk, t, true);
    for (std::size_t i = 0; i < outlen; ++i) {
        out[i] = static_cast<std::uint8_t>(h[i / 8U] >> (8U * (i % 8U)));
    }
}

/// The 8-byte BLAKE2b digest of the little-endian doubles z[0..n), read little-endian.
inline std::uint64_t hash_doubles(const double* z, std::size_t n) {
    std::vector<std::uint8_t> buf(n * 8U);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t b = 0;
        std::memcpy(&b, &z[i], 8U);
        for (int k = 0; k < 8; ++k) {
            buf[i * 8U + static_cast<std::size_t>(k)] = static_cast<std::uint8_t>(b >> (8U * k));
        }
    }
    std::uint8_t d[8];
    blake2b(buf.data(), buf.size(), d, 8U);
    std::uint64_t key = 0;
    for (int k = 7; k >= 0; --k) {
        key = (key << 8U) | d[k];
    }
    return key;
}

// ---------------------------------------------------------------------------------------------
// Feature sketch.

/// Population mean and SD of x (two passes, serial).
inline void mean_sd(const double* x, std::size_t n, double& mu, double& sd) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += x[i];
    }
    mu = s / static_cast<double>(n);
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = x[i] - mu;
        ss += d * d;
    }
    sd = std::sqrt(ss / static_cast<double>(n));
}

/// Sample weights (MITER_EXP_MCR6 with fit(sample_weight=), #58): frequency weights, a row of
/// weight w counts as w copies of the row in every statistic of the engine. w = nullptr: unit
/// weights (the unweighted code paths, unchanged).
inline double wt(const double* w, std::size_t i) noexcept {
    return (w != nullptr) ? w[i] : 1.0;
}

/// mean_sd with frequency weights (w = nullptr: mean_sd): the mean and population SD of the
/// weighted rows (sum w in place of n).
inline void mean_sd_w(const double* x, std::size_t n, const double* w, double& mu, double& sd) {
    if (w == nullptr) {
        mean_sd(x, n, mu, sd);
        return;
    }
    double s = 0.0;
    double sw = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += w[i] * x[i];
        sw += w[i];
    }
    mu = (sw > 0.0) ? s / sw : 0.0;
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = x[i] - mu;
        ss += w[i] * d * d;
    }
    sd = (sw > 0.0) ? std::sqrt(ss / sw) : 0.0;
}

/// The median of x under frequency weights w: (lo + hi) / 2, lo the smallest value whose
/// cumulative weight reaches W / 2 and hi the smallest whose cumulative weight exceeds it (W = sum
/// w): integer weights give the median of the rows repeated w times.
inline double weighted_median(const std::vector<double>& x, const double* w) {
    std::vector<std::size_t> idx(x.size());
    for (std::size_t i = 0; i < idx.size(); ++i) {
        idx[i] = i;
    }
    std::stable_sort(idx.begin(), idx.end(),
                     [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
    double W = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        W += w[i];
    }
    const double half = 0.5 * W;
    double cum = 0.0;
    double lo = std::numeric_limits<double>::quiet_NaN();
    double hi = lo;
    for (const std::size_t i : idx) {
        if (!(w[i] > 0.0)) {
            continue;
        }
        cum += w[i];
        if (std::isnan(lo) && cum >= half) {
            lo = x[i];
        }
        if (cum > half) {
            hi = x[i];
            break;
        }
    }
    if (std::isnan(lo)) {
        return x.empty() ? 0.0 : x[idx.back()];
    }
    return std::isnan(hi) ? lo : 0.5 * (lo + hi);
}

/// The sketch's input columns in stream order: for each numeric column x (median-imputed), x and
/// its above-median indicator; then for each categorical column (codes) the indicators of its up to
/// 16 most frequent codes (stable descending count after ascending code). Raw (unstandardized).
/// w (frequency weights): the weighted SD, median and code counts.
inline std::vector<std::vector<double>>
sketch_columns(std::size_t n, const std::vector<std::vector<double>>& num,
               const std::vector<std::vector<std::int32_t>>& cat, const double* w = nullptr) {
    std::vector<std::vector<double>> out;
    for (const auto& x : num) {
        out.push_back(x);
        double mu = 0.0;
        double sd = 0.0;
        mean_sd_w(x.data(), n, w, mu, sd);
        if (sd > 1e-12) {
            double med = 0.0;
            if (w != nullptr) {
                med = weighted_median(x, w);
            } else {
                std::vector<double> srt(x);
                std::sort(srt.begin(), srt.end());
                med = (n % 2U == 1U) ? srt[n / 2U] : 0.5 * (srt[n / 2U - 1U] + srt[n / 2U]);
            }
            std::vector<double> b(n);
            for (std::size_t i = 0; i < n; ++i) {
                b[i] = (x[i] > med) ? 1.0 : 0.0;
            }
            out.push_back(std::move(b));
        } else {
            out.emplace_back(); // placeholder: the old sketch skips it too (sd of x is 0)
        }
    }
    for (const auto& c : cat) {
        std::vector<std::pair<std::int32_t, double>> vc;
        if (w != nullptr) {
            std::vector<std::size_t> ord(c.size());
            for (std::size_t i = 0; i < ord.size(); ++i) {
                ord[i] = i;
            }
            std::stable_sort(ord.begin(), ord.end(),
                             [&](std::size_t a, std::size_t b) { return c[a] < c[b]; });
            for (std::size_t i = 0; i < ord.size();) {
                std::size_t j = i;
                double sw = 0.0;
                while (j < ord.size() && c[ord[j]] == c[ord[i]]) {
                    sw += w[ord[j]];
                    ++j;
                }
                if (sw > 0.0) {
                    vc.emplace_back(c[ord[i]], sw);
                }
                i = j;
            }
        } else {
            std::vector<std::int32_t> codes(c);
            std::sort(codes.begin(), codes.end());
            for (std::size_t i = 0; i < codes.size();) {
                std::size_t j = i;
                while (j < codes.size() && codes[j] == codes[i]) {
                    ++j;
                }
                vc.emplace_back(codes[i], static_cast<double>(j - i));
                i = j;
            }
        }
        std::stable_sort(vc.begin(), vc.end(),
                         [](const auto& a, const auto& b) { return a.second > b.second; });
        for (std::size_t q = 0; q < std::min<std::size_t>(16U, vc.size()); ++q) {
            std::vector<double> b(n);
            for (std::size_t i = 0; i < n; ++i) {
                b[i] = (c[i] == vc[q].first) ? 1.0 : 0.0;
            }
            out.push_back(std::move(b));
        }
    }
    return out;
}

/// F3 (r6/sketch.py streaming): each column with SD > 1e-12 standardized (population SD), signed
/// into bucket key mod 64 of a CountSketch (sign + when the key's top bit is set), key = BLAKE2b-8
/// of its little-endian doubles; up to 65 standardized columns kept exactly. More than 64 columns:
/// the buckets, else the exact columns; thin left SVD basis (singular values > max(1e-12, 1e-8
/// s_max)). Column-major n x d_out.
/// w (frequency weights): weighted standardization, each row then scaled by sqrt(w) (the left
/// basis of the rows repeated w times, one row per distinct row); the bucket key hashes the
/// unscaled z.
inline std::vector<double> sketch_f3(std::size_t n, const std::vector<std::vector<double>>& cols,
                                     std::size_t& d_out, std::size_t max_cols = 64U,
                                     const double* w = nullptr) {
    std::vector<double> buf(n * max_cols, 0.0);
    std::vector<double> saved;
    std::size_t n_saved = 0U;
    for (const auto& x : cols) {
        if (x.empty()) {
            continue;
        }
        double mu = 0.0;
        double sd = 0.0;
        mean_sd_w(x.data(), n, w, mu, sd);
        if (!(sd > 1e-12)) {
            continue;
        }
        std::vector<double> z(n);
        for (std::size_t i = 0; i < n; ++i) {
            z[i] = (x[i] - mu) / sd;
        }
        const std::uint64_t key = hash_doubles(z.data(), n);
        if (w != nullptr) {
            for (std::size_t i = 0; i < n; ++i) {
                z[i] *= std::sqrt(std::max(w[i], 0.0));
            }
        }
        double* b = buf.data() + (key % max_cols) * n;
        const double sg = ((key >> 63U) != 0U) ? 1.0 : -1.0;
        for (std::size_t i = 0; i < n; ++i) {
            b[i] += sg * z[i];
        }
        if (n_saved <= max_cols) {
            saved.insert(saved.end(), z.begin(), z.end());
            ++n_saved;
        }
    }
    d_out = 0U;
    if (n_saved == 0U) {
        return {};
    }
    if (n_saved > max_cols) {
        return left_basis(n, max_cols, std::move(buf), 1e-8, d_out);
    }
    return left_basis(n, n_saved, std::move(saved), 1e-8, d_out);
}

/// The R5 sketch (mc_spec.build_feature_sketch): the standardized columns (SD > 1e-12), above 64
/// columns a deterministic stride linspace(0, m - 1, 64); left SVD basis (s > 1e-8 s_max).
inline std::vector<double> sketch_r5(std::size_t n, const std::vector<std::vector<double>>& cols,
                                     std::size_t& d_out, std::size_t max_cols = 64U,
                                     const double* w = nullptr) {
    std::vector<std::vector<double>> zs;
    for (const auto& x : cols) {
        if (x.empty()) {
            continue;
        }
        double mu = 0.0;
        double sd = 0.0;
        mean_sd_w(x.data(), n, w, mu, sd);
        if (!(sd > 1e-12)) {
            continue;
        }
        std::vector<double> z(n);
        for (std::size_t i = 0; i < n; ++i) {
            z[i] = (x[i] - mu) / sd;
            if (w != nullptr) {
                z[i] *= std::sqrt(std::max(w[i], 0.0));
            }
        }
        zs.push_back(std::move(z));
    }
    d_out = 0U;
    if (zs.empty()) {
        return {};
    }
    std::vector<std::size_t> idx;
    const std::size_t m = zs.size();
    if (m > max_cols) {
        for (std::size_t j = 0; j < max_cols; ++j) {
            idx.push_back(
                static_cast<std::size_t>(static_cast<double>(j) * static_cast<double>(m - 1U) /
                                         static_cast<double>(max_cols - 1U)));
        }
    } else {
        for (std::size_t j = 0; j < m; ++j) {
            idx.push_back(j);
        }
    }
    std::vector<double> X(n * idx.size());
    for (std::size_t c = 0; c < idx.size(); ++c) {
        std::copy(zs[idx[c]].begin(), zs[idx[c]].end(),
                  X.begin() + static_cast<std::ptrdiff_t>(c * n));
    }
    return left_basis(n, idx.size(), std::move(X), 1e-8, d_out);
}

// ---------------------------------------------------------------------------------------------
// The split basis (sample_jl_basis_r6 with the B3 and xmp switches).

struct BasisInfo {
    double gamma = 0.0;
    std::size_t C = 1U;
    double r_res = 1.0;
};

/// rank(A) = max(1, ceil(log2(max(1, tr(A)^2 / max(sum A^2, 1e-30))))).
inline std::size_t eff_rank_log(double tr, double tr2) {
    const double r = (tr > 0.0) ? (tr * tr) / std::max(tr2, 1e-30) : 1.0;
    return std::max<std::size_t>(1U,
                                 static_cast<std::size_t>(std::ceil(std::log2(std::max(r, 1.0)))));
}

/// V (K x C, row-major) for one tree. P, Y: class-major (k n + i). Ux: the sketch, column-major
/// n x dx. normal(): the tree's standard normal draws (column-major Km1 x C, consumed in that
/// order). The C = K - 1 Helmert shortcut is R5's (xmp off). w (frequency weights, nullptr = unit):
/// the residual covariance sum w J J^T / sum w, the sketch projection Ux^T (sqrt(w) J) (Ux the
/// sqrt(w)-scaled basis of sketch_f3 / sketch_r5), the null fraction dx / (sum w - 1) and the
/// round-0 Fisher matrix sum w (diag(p) - p p^T): the statistics of the rows repeated w times.
template <class Normal>
std::vector<double> sample_basis(std::size_t n, std::size_t K, const double* P, const double* Y,
                                 const double* Ux, std::size_t dx, const std::vector<double>& B,
                                 std::size_t round_idx, bool b3, bool xmp, Normal&& normal,
                                 BasisInfo& info, std::size_t c_cap, const double* w = nullptr,
                                 std::size_t c_min = 1U) {
    const std::size_t m = K - 1U;
    // J = (P - Y) B (n x m, column-major).
    std::vector<double> J(n * m, 0.0);
    for (std::size_t k = 0; k < K; ++k) {
        const double* pk = P + k * n;
        const double* yk = Y + k * n;
        for (std::size_t j = 0; j < m; ++j) {
            const double b = B[k * m + j];
            if (b == 0.0) {
                continue;
            }
            double* jj = J.data() + j * n;
            for (std::size_t i = 0; i < n; ++i) {
                jj[i] += b * (pk[i] - yk[i]);
            }
        }
    }
    std::vector<double> GtG(m * m, 0.0);
    for (std::size_t a = 0; a < m; ++a) {
        for (std::size_t b = a; b < m; ++b) {
            double s = 0.0;
            const double* ja = J.data() + a * n;
            const double* jb = J.data() + b * n;
            if (w != nullptr) {
                for (std::size_t i = 0; i < n; ++i) {
                    s += w[i] * ja[i] * jb[i];
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    s += ja[i] * jb[i];
                }
            }
            GtG[a * m + b] = s;
            GtG[b * m + a] = s;
        }
    }
    double n_eff = static_cast<double>(n); // sum w (frequency weights)
    if (w != nullptr) {
        n_eff = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            n_eff += w[i];
        }
    }
    std::vector<double> S(m * m);
    double tr = 0.0;
    double tr2 = 0.0;
    for (std::size_t a = 0; a < m * m; ++a) {
        S[a] = GtG[a] / n_eff;
        tr2 += S[a] * S[a];
    }
    for (std::size_t a = 0; a < m; ++a) {
        tr += S[a * m + a];
    }
    info.r_res = (tr > 0.0) ? (tr * tr) / std::max(tr2, 1e-30) : 1.0;
    const std::size_t r_prior = std::min(m, eff_rank_log(tr, tr2));
    std::vector<double> S_prior(S);
    if (b3) {
        if (tr > 1e-30) {
            for (double& v : S_prior) {
                v /= tr;
            }
        } else {
            std::fill(S_prior.begin(), S_prior.end(), 0.0);
            for (std::size_t a = 0; a < m; ++a) {
                S_prior[a * m + a] = 1.0 / static_cast<double>(m);
            }
        }
    }
    double gamma = 0.0;
    std::size_t k_mp = 0U;
    std::vector<double> Ev; // descending eigenvectors of the MP system (m x m, columns)
    std::vector<double> Cov(S_prior);
    if (Ux != nullptr && dx > 0U) {
        std::vector<double> MB(dx * m, 0.0); // Ux^T J (dx x m)
        std::vector<double> sqw;
        if (w != nullptr) {
            sqw.resize(n);
            for (std::size_t i = 0; i < n; ++i) {
                sqw[i] = std::sqrt(std::max(w[i], 0.0));
            }
        }
        for (std::size_t c = 0; c < dx; ++c) {
            const double* u = Ux + c * n;
            for (std::size_t j = 0; j < m; ++j) {
                const double* jj = J.data() + j * n;
                double s = 0.0;
                if (w != nullptr) {
                    for (std::size_t i = 0; i < n; ++i) {
                        s += u[i] * (sqw[i] * jj[i]);
                    }
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        s += u[i] * jj[i];
                    }
                }
                MB[c * m + j] = s;
            }
        }
        std::vector<double> S_obs(m * m, 0.0);
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
                double s = 0.0;
                for (std::size_t c = 0; c < dx; ++c) {
                    s += MB[c * m + a] * MB[c * m + b];
                }
                S_obs[a * m + b] = s;
            }
        }
        const double fnull = static_cast<double>(dx) / std::max(n_eff - 1.0, 1.0);
        std::vector<double> S_null(m * m);
        for (std::size_t a = 0; a < m * m; ++a) {
            S_null[a] = fnull * GtG[a];
        }
        std::vector<double> Ain(m * m);
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
                const double x = b3 ? S_obs[a * m + b] - S_null[a * m + b] : S_obs[a * m + b];
                const double y = b3 ? S_obs[b * m + a] - S_null[b * m + a] : S_obs[b * m + a];
                Ain[a * m + b] = 0.5 * (x + y);
            }
        }
        std::vector<double> ew;
        std::vector<double> U;
        eigh(m, Ain, ew, U);
        Ev.assign(m * m, 0.0);
        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t i = 0; i < m; ++i) {
                Ev[i * m + j] = U[i * m + (m - 1U - j)];
            }
        }
        const double c_mp = std::pow(
            1.0 + std::sqrt(static_cast<double>(m) / std::max(static_cast<double>(dx), 1.0)), 2.0);
        std::vector<double> w(m, 0.0);
        double W_ex = 0.0;
        double w2 = 0.0;
        std::size_t n_pos = 0U;
        for (std::size_t j = 0; j < m; ++j) {
            double eo = 0.0;
            double en = 0.0;
            for (std::size_t a = 0; a < m; ++a) {
                for (std::size_t b = 0; b < m; ++b) {
                    eo += Ev[a * m + j] * S_obs[a * m + b] * Ev[b * m + j];
                    en += Ev[a * m + j] * S_null[a * m + b] * Ev[b * m + j];
                }
            }
            w[j] = std::max(0.0, eo - c_mp * en);
            W_ex += w[j];
            w2 += w[j] * w[j];
            n_pos += (w[j] > 0.0) ? 1U : 0U;
        }
        double W_null = 0.0;
        for (std::size_t a = 0; a < m; ++a) {
            W_null += S_null[a * m + a];
        }
        gamma = (W_ex > 0.0) ? W_ex / std::max(W_ex + W_null, 1e-30) : 0.0;
        if (gamma > 1e-12 && n_pos > 0U) {
            for (std::size_t a = 0; a < m; ++a) {
                for (std::size_t b = 0; b < m; ++b) {
                    double s = 0.0;
                    for (std::size_t j = 0; j < m; ++j) {
                        s += Ev[a * m + j] * (w[j] / W_ex) * Ev[b * m + j];
                    }
                    Cov[a * m + b] = gamma * s + (1.0 - gamma) * S_prior[a * m + b];
                }
            }
            const double r_sig = (W_ex * W_ex) / std::max(w2, 1e-30);
            k_mp = std::min(m, std::min(n_pos, eff_rank_log(1.0, 1.0 / std::max(r_sig, 1.0))));
        }
    }
    std::size_t C = std::min(m, std::max({r_prior, k_mp, c_min}));
    C = std::min(C, std::max<std::size_t>(c_cap, 1U));
    info.gamma = gamma;
    info.C = C;
    std::vector<double> V(K * C, 0.0);
    const auto lift = [&](const std::vector<double>& Q, std::size_t qc) {
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t c = 0; c < C; ++c) {
                double s = 0.0;
                for (std::size_t a = 0; a < m; ++a) {
                    s += B[k * m + a] * Q[a * qc + c];
                }
                V[k * C + c] = s;
            }
        }
    };
    if (!xmp && C == m) {
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t c = 0; c < C; ++c) {
                V[k * C + c] = B[k * m + c];
            }
        }
        return V;
    }
    // Gaussian draws Z = L N (m x C), L = eU sqrt(max(ew, 1e-12 max(ew_max, 1e-12))).
    const auto gauss = [&](std::size_t cols) {
        std::vector<double> sym(m * m);
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
                sym[a * m + b] = 0.5 * (Cov[a * m + b] + Cov[b * m + a]);
            }
        }
        std::vector<double> ew;
        std::vector<double> eU;
        eigh(m, sym, ew, eU);
        double emax = -std::numeric_limits<double>::infinity();
        for (const double e : ew) {
            emax = std::max(emax, e);
        }
        const double fl = 1e-12 * std::max(emax, 1e-12);
        std::vector<double> N(m * cols);
        for (std::size_t c = 0; c < cols; ++c) { // numpy fills (Km1, C) row-major; any order
            for (std::size_t a = 0; a < m; ++a) {
                N[a * cols + c] = normal();
            }
        }
        std::vector<double> Z(m * cols, 0.0);
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t c = 0; c < cols; ++c) {
                double s = 0.0;
                for (std::size_t j = 0; j < m; ++j) {
                    s += eU[a * m + j] * std::sqrt(std::max(ew[j], fl)) * N[j * cols + c];
                }
                Z[a * cols + c] = s;
            }
        }
        return Z;
    };
    std::vector<double> Mcat;
    std::size_t mc = 0U;
    if (k_mp > 0U) {
        std::size_t lead = k_mp;
        std::vector<double> Zx;
        if (round_idx == 0U) {
            // Round 0: the top C pooled-prediction Fisher directions B^T (diag(sum P) - P^T P) B.
            std::vector<double> Hk(K * K, 0.0);
            for (std::size_t a = 0; a < K; ++a) {
                const double* pa = P + a * n;
                for (std::size_t b = a; b < K; ++b) {
                    const double* pb = P + b * n;
                    double s = 0.0;
                    for (std::size_t i = 0; i < n; ++i) {
                        s += wt(w, i) * pa[i] * pb[i];
                    }
                    Hk[a * K + b] = -s;
                    Hk[b * K + a] = -s;
                }
                double ps = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    ps += wt(w, i) * pa[i];
                }
                Hk[a * K + a] += ps;
            }
            std::vector<double> Hb(m * m, 0.0);
            for (std::size_t a = 0; a < m; ++a) {
                for (std::size_t b = 0; b < m; ++b) {
                    double s = 0.0;
                    for (std::size_t k = 0; k < K; ++k) {
                        double t = 0.0;
                        for (std::size_t l = 0; l < K; ++l) {
                            t += Hk[k * K + l] * B[l * m + b];
                        }
                        s += B[k * m + a] * t;
                    }
                    Hb[a * m + b] = s;
                }
            }
            for (std::size_t a = 0; a < m; ++a) {
                for (std::size_t b = a + 1U; b < m; ++b) {
                    const double v = 0.5 * (Hb[a * m + b] + Hb[b * m + a]);
                    Hb[a * m + b] = v;
                    Hb[b * m + a] = v;
                }
            }
            std::vector<double> ew;
            std::vector<double> Qh;
            eigh(m, Hb, ew, Qh);
            Zx.assign(m * C, 0.0);
            for (std::size_t c = 0; c < C; ++c) {
                for (std::size_t a = 0; a < m; ++a) {
                    Zx[a * C + c] = Qh[a * m + (m - 1U - c)];
                }
            }
        } else {
            const std::size_t floor_keep = b3 ? 0U : 1U;
            lead = std::min(k_mp, std::max(floor_keep, C >= 1U ? C - 1U : 0U));
            Zx = gauss(C);
        }
        mc = lead + C;
        Mcat.assign(m * mc, 0.0);
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t c = 0; c < lead; ++c) {
                Mcat[a * mc + c] = Ev[a * m + c];
            }
            for (std::size_t c = 0; c < C; ++c) {
                Mcat[a * mc + lead + c] = Zx[a * C + c];
            }
        }
    } else {
        mc = C;
        Mcat = gauss(C);
    }
    const std::vector<double> Q = qr_q(m, mc, Mcat);
    lift(Q, std::min(m, mc));
    return V;
}

// ---------------------------------------------------------------------------------------------
// Class frame and per-class statistics (vbrd ClassFrame; mc_r6 hier_class_phi_fast,
// _raw_class_components_fast; mc_r5 pool_tau_nonneg; vbrd_max pool_tau).

inline double sc2(double G, double H, double Lc, double R) {
    const double Hs = std::max(H, 1e-30);
    const double x = std::min(R * std::fabs(G) / Hs, 1e12);
    const double psi = (x > 1e-4) ? (1.0 + x) * detm::log1p_det(std::max(x, 0.0)) - x
                                  : 0.5 * x * x - x * x * x / 6.0;
    const double t_sc = (2.0 * Hs / (R * R)) * psi;
    const double t_sm = (G * G) / std::max(std::max(Hs, Lc), 1e-30);
    return std::max(t_sc, t_sm);
}

inline double sec(double G, double H, double Lc, double R) {
    const double Hs = std::max(H, 1e-30);
    const double x = std::min(R * std::fabs(G) / Hs, 1e12);
    const double ratio =
        (x > 1e-6) ? x / detm::log1p_det(std::max(x, 1e-30)) : 1.0 + 0.5 * x - x * x / 12.0;
    return std::min(Hs * ratio, std::max(Hs, std::max(Lc, 1e-30)));
}

/// Class frame: g = P - Y, u = max(p(1-p), 1e-16), h = max(alpha p(1-p), 1e-16), alpha = K/(K-1);
/// us = 1/alpha, R = 1, L per row = alpha / 4. Class-major arrays (k n + i). w: the rows'
/// frequency weights (nullptr = unit), applied by every per-leaf sum below (G, H, U are per row).
struct ClassFrame {
    std::size_t n = 0U;
    std::size_t K = 0U;
    double alpha = 1.0;
    std::vector<double> G;
    std::vector<double> H;
    std::vector<double> U;
    const double* w = nullptr;

    void build(std::size_t n_, std::size_t K_, const double* P, const double* y,
               const double* w_ = nullptr, int n_threads = 1) {
        n = n_;
        K = K_;
        w = w_;
        alpha = static_cast<double>(K) / (static_cast<double>(K) - 1.0);
        G.assign(n * K, 0.0);
        H.assign(n * K, 0.0);
        U.assign(n * K, 0.0);
        const bool par_k = exp_fast::cfg().light && n_threads > 1 && n * K >= 16384U;
        static_cast<void>(n_threads);
        static_cast<void>(par_k);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (par_k)
#endif
        for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(K); ++ks) {
            const auto k = static_cast<std::size_t>(ks);
            for (std::size_t i = 0; i < n; ++i) {
                const double p = P[k * n + i];
                const double yk = (static_cast<std::size_t>(y[i]) == k) ? 1.0 : 0.0;
                G[k * n + i] = p - yk;
                U[k * n + i] = std::max(p * (1.0 - p), 1e-16);
                H[k * n + i] = std::max(alpha * p * (1.0 - p), 1e-16);
            }
        }
    }
    [[nodiscard]] double us() const { return 1.0 / alpha; }
    [[nodiscard]] double lrow() const { return 0.25 * alpha; }
};

/// hier_class_phi_fast: one phi per class (all leaves), shrunk toward the other classes' pooled
/// dispersion (factor (K-2)/(K-1)), that toward 1 (kappa = 2).
inline std::vector<double> hier_class_phi(const ClassFrame& cf, const std::uint32_t* lid,
                                          std::size_t Lv, double kappa = 2.0, int n_threads = 1) {
    const std::size_t K = cf.K;
    const std::size_t n = cf.n;
    const double* w = cf.w;
    std::vector<double> cnt(Lv, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        cnt[lid[i]] += wt(w, i);
    }
    std::vector<double> S_arr(K, 0.0);
    std::vector<double> U_arr(K, 0.0);
    std::vector<double> V_arr(K, 0.0);
    std::vector<double> ws_arr(K, 1.0);
    const bool par_k = exp_fast::cfg().light && n_threads > 1 && n * K >= 16384U;
    static_cast<void>(n_threads);
    static_cast<void>(par_k);
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (par_k)
#endif
    {
        std::vector<double> G(Lv);
        std::vector<double> H(Lv);
        std::vector<double> U(Lv);
        std::vector<double> S(Lv);
        std::vector<double> hu(Lv);
        std::vector<double> h2(Lv);
        std::vector<double> mu(Lv);
        std::vector<char> good(Lv);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(K); ++ks) {
            const auto k = static_cast<std::size_t>(ks);
            const double* g = cf.G.data() + k * n;
            const double* h = cf.H.data() + k * n;
            const double* u = cf.U.data() + k * n;
            std::fill(G.begin(), G.end(), 0.0);
            std::fill(H.begin(), H.end(), 0.0);
            std::fill(U.begin(), U.end(), 0.0);
            std::fill(S.begin(), S.end(), 0.0);
            std::fill(hu.begin(), hu.end(), 0.0);
            std::fill(h2.begin(), h2.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const double wi = wt(w, i);
                G[lid[i]] += wi * g[i];
                H[lid[i]] += wi * h[i];
                U[lid[i]] += wi * u[i];
                hu[lid[i]] += wi * h[i] * u[i];
                h2[lid[i]] += wi * h[i] * h[i];
            }
            for (std::size_t l = 0; l < Lv; ++l) {
                mu[l] = (H[l] > 0.0) ? G[l] / std::max(H[l], 1e-30) : 0.0;
            }
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t l = lid[i];
                const double r = g[i] - h[i] * mu[l];
                S[l] += wt(w, i) * r * r;
            }
            double Sk = 0.0;
            double Uk = 0.0;
            for (std::size_t l = 0; l < Lv; ++l) {
                const bool valid = cnt[l] >= 2.0 && H[l] > 0.0 && U[l] > 0.0;
                const double Ue = valid ? U[l] - 2.0 * hu[l] / std::max(H[l], 1e-30) +
                                              U[l] * h2[l] / std::max(H[l] * H[l], 1e-30)
                                        : 0.0;
                good[l] = (valid && Ue > 1e-18) ? 1 : 0;
                if (good[l] != 0) {
                    Sk += S[l];
                    Uk += Ue;
                }
            }
            S_arr[k] = Sk;
            U_arr[k] = Uk;
            const double pk = (Uk > 0.0) ? Sk / std::max(Uk, 1e-30) : 0.0;
            double Vk = 0.0;
            double wsn = 0.0;
            double ing = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t l = lid[i];
                if (good[l] == 0) {
                    continue;
                }
                const double wi = wt(w, i);
                const double r = g[i] - h[i] * mu[l];
                const double dq = r * r - pk * u[i];
                Vk += wi * dq * dq;
                wsn += wi * (cf.alpha * u[i] / std::max(h[i], 1e-30));
                ing += wi;
            }
            V_arr[k] = Vk;
            ws_arr[k] = (ing > 0.0) ? wsn / ing : 1.0;
        }
    }
    double U_sum = 0.0;
    double S_sum = 0.0;
    double V_sum = 0.0;
    double ws_all = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        U_sum += U_arr[k];
        S_sum += S_arr[k];
        V_sum += V_arr[k];
        ws_all += ws_arr[k];
    }
    ws_all /= static_cast<double>(K);
    std::vector<double> phi(K, 1.0);
    if (!(U_sum > 0.0)) {
        return phi;
    }
    const double fac =
        static_cast<double>(K - 2U) / static_cast<double>(std::max<std::size_t>(K - 1U, 1U));
    for (std::size_t k = 0; k < K; ++k) {
        const double U_oth_raw = U_sum - U_arr[k];
        const double S_oth_raw = S_sum - S_arr[k];
        const double V_oth_raw = V_sum - V_arr[k];
        double prior = 1.0;
        if (fac > 0.0 && U_oth_raw > 1e-18) {
            const double phi_oth = S_oth_raw / std::max(U_oth_raw, 1e-30);
            const double U_oth = fac * U_oth_raw;
            const double V_oth = fac * V_oth_raw;
            const double ne = (U_oth * U_oth) / std::max(V_oth + std::pow(ws_all, 4.0), 1e-30);
            prior = std::max((ne * phi_oth + kappa) / (ne + kappa), 1e-4);
        }
        if (U_arr[k] > 0.0) {
            const double pk = S_arr[k] / std::max(U_arr[k], 1e-30);
            const double ne =
                (U_arr[k] * U_arr[k]) / std::max(V_arr[k] + std::pow(ws_arr[k], 4.0), 1e-30);
            phi[k] = std::max((ne * pk + kappa * prior) / (ne + kappa), 1e-4);
        } else {
            phi[k] = prior;
        }
    }
    return phi;
}

/// The freeze-off phi: per class the level's eb_var phi (fit_level_noise_v21 eb_var, kappa 2,
/// alpha_K = alpha), in the prototype's units (nu = U phi / H).
inline double eb_var_phi_d(std::size_t n, const double* g, const double* h, const double* u,
                           const std::uint32_t* lid, std::size_t Lv, const double* w = nullptr,
                           double kappa = 2.0) {
    std::vector<double> cnt(Lv, 0.0);
    std::vector<double> G(Lv, 0.0);
    std::vector<double> H(Lv, 0.0);
    std::vector<double> HU(Lv, 0.0);
    std::vector<double> UU(Lv, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t l = lid[i];
        const double wi = wt(w, i);
        cnt[l] += wi;
        G[l] += wi * g[i];
        H[l] += wi * h[i];
        HU[l] += wi * h[i] * u[i];
        UU[l] += wi * u[i];
    }
    std::vector<char> good(Lv, 0);
    std::vector<double> mu(Lv, 0.0);
    double Ut = 0.0;
    for (std::size_t l = 0; l < Lv; ++l) {
        if (cnt[l] >= 2.0 && H[l] > 0.0) {
            const double ue = UU[l] - HU[l] / H[l];
            if (ue > 1e-18) {
                good[l] = 1;
                mu[l] = G[l] / H[l];
                Ut += ue;
            }
        }
    }
    if (!(Ut > 0.0)) {
        return 1.0;
    }
    double S = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (good[lid[i]] != 0) {
            const double r = g[i] - h[i] * mu[lid[i]];
            S += wt(w, i) * r * r;
        }
    }
    const double phi_raw = S / Ut;
    double vs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (good[lid[i]] != 0) {
            const double r = g[i] - h[i] * mu[lid[i]];
            const double e = r * r - phi_raw * u[i];
            vs += wt(w, i) * e * e;
        }
    }
    const double ne = Ut * Ut / (vs + 1.0);
    double phi = (ne * phi_raw + kappa) / (ne + kappa);
    if (!std::isfinite(phi)) {
        phi = 1.0;
    }
    return std::max(phi, 1e-4);
}

inline std::vector<double> class_phi(const ClassFrame& cf, const std::uint32_t* lid, std::size_t Lv,
                                     bool freeze, int n_threads = 1) {
    if (freeze) {
        return hier_class_phi(cf, lid, Lv, 2.0, n_threads);
    }
    std::vector<double> phi(cf.K);
    const bool par_k = exp_fast::cfg().light && n_threads > 1 && cf.n * cf.K >= 16384U;
    static_cast<void>(n_threads);
    static_cast<void>(par_k);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (par_k)
#endif
    for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(cf.K); ++ks) {
        const auto k = static_cast<std::size_t>(ks);
        phi[k] = eb_var_phi_d(cf.n, cf.G.data() + k * cf.n, cf.H.data() + k * cf.n,
                              cf.U.data() + k * cf.n, lid, Lv, cf.w);
    }
    return phi;
}

/// Normal-normal EB pooling of per-class variances (pool_tau_nonneg with nonneg, else pool_tau).
inline std::vector<double> pool_tau(const std::vector<double>& e, const std::vector<double>& W,
                                    const std::vector<double>& df, const std::vector<double>& nu,
                                    bool nonneg) {
    const std::size_t K = e.size();
    std::vector<double> tau(K, 0.0);
    std::vector<char> ok(K, 0);
    std::size_t n_ok = 0U;
    double se = 0.0;
    double sw = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        ok[k] = (W[k] > 1e-12 && df[k] > 0.0 && nu[k] > 0.0) ? 1 : 0;
        if (ok[k] != 0) {
            ++n_ok;
            se += e[k];
            sw += W[k];
        }
    }
    if (n_ok == 0U) {
        return tau;
    }
    std::vector<double> th(K, 0.0);
    std::vector<double> s2(K, nonneg ? 0.0 : std::numeric_limits<double>::infinity());
    for (std::size_t k = 0; k < K; ++k) {
        if (ok[k] != 0) {
            th[k] = e[k] / std::max(W[k], 1e-30);
            const double r = nu[k] / std::max(W[k], 1e-30);
            s2[k] = r * r * (2.0 * df[k] + 4.0 * std::max(e[k] / std::max(nu[k], 1e-30), 0.0));
        }
    }
    double tau_bar = se / sw;
    if (nonneg) {
        tau_bar = std::max(0.0, tau_bar);
    }
    double A = 0.0;
    if (n_ok >= 2U) {
        double acc = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            if (ok[k] != 0) {
                acc += (th[k] - tau_bar) * (th[k] - tau_bar) - s2[k];
            }
        }
        A = std::max(0.0, acc / static_cast<double>(n_ok));
    }
    for (std::size_t k = 0; k < K; ++k) {
        double Bk = 1.0;
        if (ok[k] != 0) {
            Bk = s2[k] / std::max(s2[k] + A, 1e-300);
            if (nonneg) {
                Bk = std::clamp(Bk, 0.0, 1.0);
            } else if (!std::isfinite(Bk)) {
                Bk = 1.0;
            }
        }
        tau[k] = std::max(0.0, tau_bar + (1.0 - Bk) * ((ok[k] != 0) ? th[k] - tau_bar : 0.0));
    }
    return tau;
}

struct ClassComp {
    std::vector<double> e_m, W_m, df_m, nu_u, e_i, W_i, df_i;
    explicit ClassComp(std::size_t K)
        : e_m(K, 0.0), W_m(K, 0.0), df_m(K, 0.0), nu_u(K, 0.0), e_i(K, 0.0), W_i(K, 0.0),
          df_i(K, 0.0) {}
};

/// _raw_class_components_fast (active_df, min_c = 1): the per-class main / interaction evidence
/// of one level's fixed partition. lid: parent ids (< Lv); gor: 1 = right.
inline ClassComp raw_class_components(const ClassFrame& cf, const std::uint32_t* lid,
                                      const std::uint8_t* gor, std::size_t Lv, bool sandwich,
                                      bool freeze, int n_threads = 1) {
    const std::size_t K = cf.K;
    const std::size_t n = cf.n;
    const double* w = cf.w;
    ClassComp out(K);
    std::vector<double> leaf_c(Lv, 0.0);
    std::vector<double> cl(Lv, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        leaf_c[lid[i]] += wt(w, i);
        if (gor[i] == 0U) {
            cl[lid[i]] += wt(w, i);
        }
    }
    bool any_sp = false;
    for (std::size_t l = 0; l < Lv; ++l) {
        any_sp = any_sp || leaf_c[l] >= 2.0;
    }
    if (!any_sp) {
        return out;
    }
    const std::vector<double> phi = class_phi(cf, lid, Lv, freeze, n_threads);
    const double us = cf.us();
    const double Lrow = cf.lrow();
    const bool par_k = exp_fast::cfg().light && n_threads > 1 && n * K >= 16384U;
    static_cast<void>(n_threads);
    static_cast<void>(par_k);
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (par_k)
#endif
    {
        std::vector<double> lg(Lv);
        std::vector<double> lh(Lv);
        std::vector<double> gl(Lv);
        std::vector<double> hl(Lv);
        std::vector<double> lq(sandwich ? Lv : 0U);
        std::vector<double> ql(sandwich ? Lv : 0U);
        std::vector<double> mu(sandwich ? Lv : 0U);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(K); ++ks) {
            const auto k = static_cast<std::size_t>(ks);
            const double* g = cf.G.data() + k * n;
            const double* h = cf.H.data() + k * n;
            std::fill(lg.begin(), lg.end(), 0.0);
            std::fill(lh.begin(), lh.end(), 0.0);
            std::fill(gl.begin(), gl.end(), 0.0);
            std::fill(hl.begin(), hl.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const double wi = wt(w, i);
                lg[lid[i]] += wi * g[i];
                lh[lid[i]] += wi * h[i];
                if (gor[i] == 0U) {
                    gl[lid[i]] += wi * g[i];
                    hl[lid[i]] += wi * h[i];
                }
            }
            if (sandwich) {
                std::fill(lq.begin(), lq.end(), 0.0);
                std::fill(ql.begin(), ql.end(), 0.0);
                for (std::size_t l = 0; l < Lv; ++l) {
                    mu[l] = (lh[l] > 0.0) ? lg[l] / std::max(lh[l], 1e-30) : 0.0;
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint32_t l = lid[i];
                    const double r = g[i] - h[i] * mu[l];
                    lq[l] += wt(w, i) * r * r;
                    if (gor[i] == 0U) {
                        ql[l] += wt(w, i) * r * r;
                    }
                }
            }
            double s_k = 0.0;
            double nu_k = 0.0;
            double Wc = 0.0;
            double w2 = 0.0;
            double c_tot = 0.0;
            double a = 0.0;
            double Om = 0.0;
            double df_tot = 0.0;
            double u_sum = 0.0;
            for (std::size_t l = 0; l < Lv; ++l) {
                if (!(leaf_c[l] >= 2.0)) {
                    continue;
                }
                const double c_l = cl[l];
                const double c_r = leaf_c[l] - c_l;
                const double h_r = lh[l] - hl[l];
                const double g_r = lg[l] - gl[l];
                if (!(c_l >= 1.0 && c_r >= 1.0 && hl[l] > 1e-12 && h_r > 1e-12)) {
                    continue;
                }
                const double lL = leaf_c[l] * Lrow;
                const double Ll = c_l * Lrow;
                const double Lr = lL - Ll;
                const double tp = sc2(lg[l], lh[l], lL, 1.0);
                const double T =
                    std::max(sc2(gl[l], hl[l], Ll, 1.0) + sc2(g_r, h_r, Lr, 1.0) - tp, 0.0);
                const double hle = sec(gl[l], hl[l], Ll, 1.0);
                const double hre = sec(g_r, h_r, Lr, 1.0);
                const double ul = hl[l] * us;
                const double ur = lh[l] * us - ul;
                const double lhs = std::max(lh[l], 1e-30);
                const double qlo = ul * phi[k] / std::max(hl[l], 1e-30);
                const double qro = ur * phi[k] / std::max(h_r, 1e-30);
                double nu = (h_r * qlo + hl[l] * qro) / lhs;
                if (sandwich) {
                    const double qr = lq[l] - ql[l];
                    const double nus =
                        (h_r * (ql[l] / std::max(hle, 1e-30)) + hl[l] * (qr / std::max(hre, 1e-30))) /
                        lhs;
                    nu = std::max(nu, nus);
                }
                s_k += 1.0;
                nu_k += nu;
                const double ww = hle * hre / std::max(hle + hre, 1e-30);
                Wc += ww;
                w2 += ww * ww;
                const double nus = std::max(nu, 1e-30);
                const double ratio = T / nus;
                c_tot += ratio;
                const double sgn =
                    (g_r / std::max(h_r, 1e-30) - gl[l] / std::max(hl[l], 1e-30) >= 0.0) ? 1.0 : -1.0;
                const double z = sgn * std::sqrt(std::max(ratio, 0.0));
                const double om = ww / nus;
                a += std::sqrt(om) * z;
                Om += om;
                const double ua = std::max(lh[l] * us, 0.0);
                df_tot += -std::expm1(-ua);
                u_sum += ua;
            }
            if (!(s_k > 0.0 && nu_k > 0.0)) {
                continue;
            }
            const double nu_u = nu_k / s_k;
            const double W_int = (s_k > 1.0) ? std::max(Wc - w2 / std::max(Wc, 1e-30), 0.0) : 0.0;
            const double c_main = (s_k > 1.0) ? (a * a) / std::max(Om, 1e-30) : c_tot;
            const double df_main = -std::expm1(-u_sum);
            const double df_int = std::max(0.0, df_tot - df_main);
            out.nu_u[k] = nu_u;
            out.e_m[k] = (c_main - df_main) * nu_u;
            out.W_m[k] = Wc;
            out.df_m[k] = std::max(df_main, 1e-6);
            if (s_k > 1.0 && W_int > 1e-12 && df_int > 1e-6) {
                const double c_int = std::max(c_tot - c_main, 0.0);
                out.e_i[k] = (c_int - df_int) * nu_u;
                out.W_i[k] = 2.0 * W_int;
                out.df_i[k] = df_int;
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// The leaf MAP (mc_r5 solve_map_coupled_r5 with F7: the linear term kept, start at zero).

/// argmin_delta sum_rows CE(F_i + delta, y_i) + .5 sum_{k fin} Pp_k (delta_k - m_k)^2 + .5 delta^T
/// Qx delta, sum delta = 0, delta_k = m_k off the finite set; Helmert coordinates of the active
/// classes, Newton (ridge 1e-12) with 15 halvings, at most 25 iterations. F: rows x K (row-major).
/// wl: the rows' frequency weights (nullptr = unit): sum_rows w_i CE(F_i + delta, y_i).
inline std::vector<double> solve_map_coupled(std::size_t n_l, std::size_t K, const double* F,
                                             const std::uint32_t* y, const double* Pp,
                                             const double* mvec, const double* Qx,
                                             const std::vector<double>& B_full, int max_iter = 25,
                                             const double* wl = nullptr) {
    std::vector<std::size_t> act;
    for (std::size_t k = 0; k < K; ++k) {
        if (std::isfinite(Pp[k])) {
            act.push_back(k);
        }
    }
    std::vector<double> mf(mvec, mvec + K);
    const std::size_t na = act.size();
    if (na <= 1U) {
        return mf;
    }
    const std::size_t dim = na - 1U;
    // Br: K x dim (zero rows off the active set).
    std::vector<double> Br(K * dim, 0.0);
    if (na == K) {
        Br = B_full;
    } else {
        const std::vector<double> Bs = helmert(na);
        for (std::size_t a = 0; a < na; ++a) {
            for (std::size_t j = 0; j < dim; ++j) {
                Br[act[a] * dim + j] = Bs[a * dim + j];
            }
        }
    }
    // Qp = Br^T (diag(Pp on act) + Qx restricted) Br, b_lin = Br^T Qx m (rows of act).
    std::vector<double> Qtot(K * K, 0.0);
    for (std::size_t a = 0; a < na; ++a) {
        for (std::size_t b = 0; b < na; ++b) {
            Qtot[act[a] * K + act[b]] = Qx[act[a] * K + act[b]];
        }
        Qtot[act[a] * K + act[a]] += Pp[act[a]];
    }
    std::vector<double> Qp(dim * dim, 0.0);
    {
        // QtB = Qtot Br (K x dim), same summation order: O(K^3), bit-identical to the O(K^4) loop.
        std::vector<double> QtB(K * dim, 0.0);
        for (std::size_t a = 0; a < K; ++a) {
            for (std::size_t j = 0; j < dim; ++j) {
                double t = 0.0;
                for (std::size_t b = 0; b < K; ++b) {
                    t += Qtot[a * K + b] * Br[b * dim + j];
                }
                QtB[a * dim + j] = t;
            }
        }
        for (std::size_t i = 0; i < dim; ++i) {
            for (std::size_t j = 0; j < dim; ++j) {
                double s = 0.0;
                for (std::size_t a = 0; a < K; ++a) {
                    if (Br[a * dim + i] == 0.0) {
                        continue;
                    }
                    s += Br[a * dim + i] * QtB[a * dim + j];
                }
                Qp[i * dim + j] = s;
            }
        }
    }
    std::vector<double> b_lin(dim, 0.0);
    for (std::size_t j = 0; j < dim; ++j) {
        double s = 0.0;
        for (std::size_t a = 0; a < K; ++a) {
            if (Br[a * dim + j] == 0.0) {
                continue;
            }
            double t = 0.0;
            for (std::size_t b = 0; b < K; ++b) {
                t += Qx[a * K + b] * mf[b];
            }
            s += Br[a * dim + j] * t;
        }
        b_lin[j] = s;
    }
    std::vector<double> F0(n_l * K);
    for (std::size_t i = 0; i < n_l; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            F0[i * K + k] = F[i * K + k] + mf[k];
        }
    }
    std::vector<double> ycnt(K, 0.0);
    for (std::size_t i = 0; i < n_l; ++i) {
        ycnt[y[i]] += wt(wl, i);
    }
    const auto fval = [&](const std::vector<double>& u, const std::vector<double>& th) {
        double f = 0.0;
        for (std::size_t i = 0; i < n_l; ++i) {
            const double* z = F0.data() + i * K;
            double mx = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
                mx = std::max(mx, z[k] + u[k]);
            }
            double se = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                se += detm::exp_det(z[k] + u[k] - mx);
            }
            f += wt(wl, i) * (mx + detm::log_det(se) - (z[y[i]] + u[y[i]]));
        }
        double q = 0.0;
        double l = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            double t = 0.0;
            for (std::size_t j = 0; j < dim; ++j) {
                t += Qp[i * dim + j] * th[j];
            }
            q += th[i] * t;
            l += b_lin[i] * th[i];
        }
        return f + 0.5 * q + l;
    };
    std::vector<double> p(K);
    const bool light = exp_fast::cfg().light;
    const auto eval_f_p_H = [&](const std::vector<double>& u, const std::vector<double>& th,
                                std::vector<double>& ps_out, std::vector<double>& ha_out) {
        std::fill(ps_out.begin(), ps_out.end(), 0.0);
        std::fill(ha_out.begin(), ha_out.end(), 0.0);
        double f = 0.0;
        const bool full_act = (na == K);
        for (std::size_t i = 0; i < n_l; ++i) {
            const double* z = F0.data() + i * K;
            double mx = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
                mx = std::max(mx, z[k] + u[k]);
            }
            const double se = simd_math::exp_det_shifted_sum(z, u.data(), mx, p.data(), K);
            const double wi = wt(wl, i);
            f += wi * (mx + detm::log_det(se) - (z[y[i]] + u[y[i]]));
            const double inv_se = 1.0 / se;
            for (std::size_t k = 0; k < K; ++k) {
                p[k] *= inv_se;
                ps_out[k] += wi * p[k];
            }
            if (full_act) {
                for (std::size_t a = 0; a < K; ++a) {
                    const double pa = wi * p[a];
                    double* row = ha_out.data() + a * K;
                    for (std::size_t b = a; b < K; ++b) {
                        row[b] -= pa * p[b];
                    }
                }
            } else {
                for (std::size_t a = 0; a < na; ++a) {
                    const std::size_t ia = act[a];
                    const double pa = wi * p[ia];
                    double* row = ha_out.data() + ia * K;
                    for (std::size_t b = a; b < na; ++b) {
                        const std::size_t ib = act[b];
                        row[ib] -= pa * p[ib];
                    }
                }
            }
        }
        if (full_act) {
            for (std::size_t a = 0; a < K; ++a) {
                ha_out[a * K + a] += ps_out[a];
                for (std::size_t b = a + 1U; b < K; ++b) {
                    ha_out[b * K + a] = ha_out[a * K + b];
                }
            }
        } else {
            for (std::size_t a = 0; a < na; ++a) {
                const std::size_t ia = act[a];
                ha_out[ia * K + ia] += ps_out[ia];
                for (std::size_t b = a + 1U; b < na; ++b) {
                    const std::size_t ib = act[b];
                    ha_out[ib * K + ia] = ha_out[ia * K + ib];
                }
            }
        }
        double q = 0.0;
        double l = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            double t = 0.0;
            for (std::size_t j = 0; j < dim; ++j) {
                t += Qp[i * dim + j] * th[j];
            }
            q += th[i] * t;
            l += b_lin[i] * th[i];
        }
        return f + 0.5 * q + l;
    };
    std::vector<double> th(dim, 0.0);
    std::vector<double> u(K, 0.0);
    std::vector<double> psum(K);
    std::vector<double> Ha(K * K);
    std::vector<double> psum_next(light ? K : 0U);
    std::vector<double> Ha_next(light ? K * K : 0U);
    bool have_state = false;
    double f = 0.0;
    if (light) {
        f = eval_f_p_H(u, th, psum, Ha);
        have_state = true;
    } else {
        f = fval(u, th);
    }
    for (int it = 0; it < max_iter; ++it) {
        if (!have_state) {
            std::fill(psum.begin(), psum.end(), 0.0);
            std::fill(Ha.begin(), Ha.end(), 0.0);
            for (std::size_t i = 0; i < n_l; ++i) {
                const double* z = F0.data() + i * K;
                double mx = -std::numeric_limits<double>::infinity();
                for (std::size_t k = 0; k < K; ++k) {
                    mx = std::max(mx, z[k] + u[k]);
                }
                double se = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    p[k] = detm::exp_det(z[k] + u[k] - mx);
                    se += p[k];
                }
                const double wi = wt(wl, i);
                for (std::size_t k = 0; k < K; ++k) {
                    p[k] /= se;
                    psum[k] += wi * p[k];
                }
                for (std::size_t a = 0; a < na; ++a) {
                    const double pa = wi * p[act[a]];
                    for (std::size_t b = 0; b < na; ++b) {
                        Ha[act[a] * K + act[b]] -= pa * p[act[b]];
                    }
                }
            }
            for (std::size_t a = 0; a < na; ++a) {
                Ha[act[a] * K + act[a]] += psum[act[a]];
            }
        }
        have_state = false;
        std::vector<double> g(dim, 0.0);
        std::vector<double> Hm(dim * dim, 0.0);
        // HaB = Ha Br (K x dim), each entry summed over b in the same order as before: the cached
        // product makes the Hessian projection O(K^3) instead of O(K^4), bit-identical.
        std::vector<double> HaB(K * dim, 0.0);
        for (std::size_t a = 0; a < K; ++a) {
            for (std::size_t j = 0; j < dim; ++j) {
                double t = 0.0;
                for (std::size_t b = 0; b < K; ++b) {
                    t += Ha[a * K + b] * Br[b * dim + j];
                }
                HaB[a * dim + j] = t;
            }
        }
        for (std::size_t i = 0; i < dim; ++i) {
            double s = 0.0;
            for (std::size_t a = 0; a < K; ++a) {
                s += Br[a * dim + i] * (psum[a] - ycnt[a]);
            }
            double q = 0.0;
            for (std::size_t j = 0; j < dim; ++j) {
                q += Qp[i * dim + j] * th[j];
            }
            g[i] = s + q + b_lin[i];
            for (std::size_t j = 0; j < dim; ++j) {
                double hs = 0.0;
                for (std::size_t a = 0; a < K; ++a) {
                    if (Br[a * dim + i] == 0.0) {
                        continue;
                    }
                    hs += Br[a * dim + i] * HaB[a * dim + j];
                }
                Hm[i * dim + j] = hs + Qp[i * dim + j] + ((i == j) ? 1e-12 : 0.0);
            }
        }
        std::vector<double> dth(g);
        if (!solve(dim, Hm, dth)) {
            break;
        }
        double mx = 0.0;
        for (double& v : dth) {
            v = -v;
            mx = std::max(mx, std::fabs(v));
        }
        if (mx < 1e-9) {
            break;
        }
        double step = 1.0;
        bool moved = false;
        for (int h = 0; h < 15; ++h) {
            std::vector<double> tn(dim);
            for (std::size_t j = 0; j < dim; ++j) {
                tn[j] = th[j] + step * dth[j];
            }
            std::vector<double> un(K, 0.0);
            for (std::size_t a = 0; a < K; ++a) {
                double s = 0.0;
                for (std::size_t j = 0; j < dim; ++j) {
                    s += Br[a * dim + j] * tn[j];
                }
                un[a] = s;
            }
            const double fn = (light && h == 0) ? eval_f_p_H(un, tn, psum_next, Ha_next)
                                                : fval(un, tn);
            if (fn <= f + 1e-12) {
                th = tn;
                u = un;
                f = fn;
                if (light && h == 0) {
                    psum.swap(psum_next);
                    Ha.swap(Ha_next);
                    have_state = true;
                }
                moved = true;
                break;
            }
            step *= 0.5;
        }
        if (!moved) {
            break;
        }
    }
    std::vector<double> delta(K);
    double mean = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        delta[k] = mf[k] + u[k];
        mean += delta[k];
    }
    mean /= static_cast<double>(K);
    for (double& d : delta) {
        d -= mean;
    }
    return delta;
}

// ---------------------------------------------------------------------------------------------
// Orthogonal-complement check of a level's winning bit (grow_tree_mc_r5 fr_perp): the partition's
// chi-square on the complement channels, q_orth = sbb(u, 1); q = 1 - (1 - q)(1 - q_orth).

/// Projected frame of basis W (K x c, row-major): g = (P - Y) W, h = u = max(P W^2 - (P W)^2,
/// 1e-16), R = max(range(W), 1e-12) per channel. Channel-major (c n + i).
struct ProjStats {
    std::size_t c = 0U;
    std::vector<double> g;
    std::vector<double> h;
    std::vector<double> R;
    const double* w = nullptr; // the rows' frequency weights (partition_u; nullptr = unit)
};

inline ProjStats proj_frame(std::size_t n, std::size_t K, const double* P, const double* y,
                            const double* W, std::size_t c, int n_threads = 1) {
    ProjStats f;
    f.c = c;
    f.g.assign(n * c, 0.0);
    f.h.assign(n * c, 0.0);
    f.R.assign(c, 0.0);
    const bool par_c = exp_fast::cfg().light && n_threads > 1 && c >= 2U && n * K >= 16384U;
    static_cast<void>(n_threads);
    static_cast<void>(par_c);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (par_c)
#endif
    for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(c); ++js) {
        const auto j = static_cast<std::size_t>(js);
        double lo = std::numeric_limits<double>::infinity();
        double hi = -lo;
        for (std::size_t k = 0; k < K; ++k) {
            lo = std::min(lo, W[k * c + j]);
            hi = std::max(hi, W[k * c + j]);
        }
        f.R[j] = std::max(hi - lo, 1e-12);
        for (std::size_t i = 0; i < n; ++i) {
            double gv = 0.0;
            double pv = 0.0;
            double pv2 = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                const double p = P[k * n + i];
                const double w = W[k * c + j];
                const double yk = (static_cast<std::size_t>(y[i]) == k) ? 1.0 : 0.0;
                gv += (p - yk) * w;
                pv += p * w;
                pv2 += p * w * w;
            }
            f.g[j * n + i] = gv;
            f.h[j * n + i] = std::max(pv2 - pv * pv, 1e-16);
        }
    }
    return f;
}

/// -ln p (lp_chi) of a fixed partition on a projected frame (part_stats, min_c = 1).
inline double partition_u(const ProjStats& fr, std::size_t n, const std::uint32_t* lid,
                          const std::uint8_t* gor, std::size_t Lv, bool sandwich, bool& has) {
    has = false;
    const double* w = fr.w;
    std::vector<double> leaf_c(Lv, 0.0);
    std::vector<double> cl(Lv, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        leaf_c[lid[i]] += wt(w, i);
        cl[lid[i]] += (gor[i] == 0U) ? wt(w, i) : 0.0;
    }
    double c_tot = 0.0;
    double df = 0.0;
    double nu_all = 0.0;
    double cmm = 0.0;
    double dfm = 0.0;
    std::vector<char> split_l(Lv, 0);
    std::vector<double> lg(Lv);
    std::vector<double> lh(Lv);
    std::vector<double> gl(Lv);
    std::vector<double> hl(Lv);
    std::vector<double> lq(Lv);
    std::vector<double> ql(Lv);
    for (std::size_t j = 0; j < fr.c; ++j) {
        const double* g = fr.g.data() + j * n;
        const double* h = fr.h.data() + j * n;
        const double phi = eb_var_phi_d(n, g, h, h, lid, Lv, w);
        const double R = fr.R[j];
        const double Lrow = 0.25 * R * R;
        std::fill(lg.begin(), lg.end(), 0.0);
        std::fill(lh.begin(), lh.end(), 0.0);
        std::fill(gl.begin(), gl.end(), 0.0);
        std::fill(hl.begin(), hl.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double wi = wt(w, i);
            lg[lid[i]] += wi * g[i];
            lh[lid[i]] += wi * h[i];
            if (gor[i] == 0U) {
                gl[lid[i]] += wi * g[i];
                hl[lid[i]] += wi * h[i];
            }
        }
        if (sandwich) {
            std::fill(lq.begin(), lq.end(), 0.0);
            std::fill(ql.begin(), ql.end(), 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t l = lid[i];
                const double mu = (lh[l] > 0.0) ? lg[l] / std::max(lh[l], 1e-30) : 0.0;
                const double r = g[i] - h[i] * mu;
                const double wi = wt(w, i);
                lq[l] += wi * r * r;
                ql[l] += (gor[i] == 0U) ? wi * r * r : 0.0;
            }
        }
        double a = 0.0;
        double Om = 0.0;
        bool any = false;
        for (std::size_t l = 0; l < Lv; ++l) {
            const double c_r = leaf_c[l] - cl[l];
            const double h_r = lh[l] - hl[l];
            const double g_r = lg[l] - gl[l];
            if (!(cl[l] >= 1.0 && c_r >= 1.0 && hl[l] > 1e-12 && h_r > 1e-12)) {
                continue;
            }
            any = true;
            split_l[l] = 1;
            const double lL = leaf_c[l] * Lrow;
            const double Ll = cl[l] * Lrow;
            const double Lr = lL - Ll;
            const double T = std::max(
                sc2(gl[l], hl[l], Ll, R) + sc2(g_r, h_r, Lr, R) - sc2(lg[l], lh[l], lL, R), 0.0);
            const double hle = sec(gl[l], hl[l], Ll, R);
            const double hre = sec(g_r, h_r, Lr, R);
            const double lhs = std::max(lh[l], 1e-30);
            double nu = (h_r * (hl[l] * phi / std::max(hl[l], 1e-30)) +
                         hl[l] * (h_r * phi / std::max(h_r, 1e-30))) /
                        lhs;
            if (sandwich) {
                const double qr = lq[l] - ql[l];
                nu = std::max(nu, (h_r * (ql[l] / std::max(hle, 1e-30)) +
                                   hl[l] * (qr / std::max(hre, 1e-30))) /
                                      lhs);
            }
            nu_all += nu;
            const double nus = std::max(nu, 1e-30);
            const double ratio = T / nus;
            c_tot += ratio;
            df += 1.0;
            const double w = hle * hre / std::max(hle + hre, 1e-30);
            const double sgn =
                (g_r / std::max(h_r, 1e-30) - gl[l] / std::max(hl[l], 1e-30) >= 0.0) ? 1.0 : -1.0;
            const double om = w / nus;
            a += std::sqrt(om) * sgn * std::sqrt(std::max(ratio, 0.0));
            Om += om;
        }
        if (any) {
            cmm += (a * a) / std::max(Om, 1e-30);
            dfm += 1.0;
        }
    }
    double s = 0.0;
    for (std::size_t l = 0; l < Lv; ++l) {
        s += (split_l[l] != 0) ? 1.0 : 0.0;
    }
    if (!(s > 0.0) || !(nu_all > 0.0)) {
        return 0.0;
    }
    has = true;
    const double lp_all = exp_a1::log_chi2_sf(df, std::max(c_tot, 0.0));
    if (s <= 1.0) {
        return -lp_all;
    }
    const double lp_main = exp_a1::log_chi2_sf(dfm, std::max(cmm, 0.0));
    return -std::min(0.0, std::min(lp_main, lp_all) + std::log(2.0));
}

// ---------------------------------------------------------------------------------------------
// B6 damping.

/// The next kappa from a tree's unscaled update v (rows x K, row-major per row) at P, Y: predicted
/// gain D = -sum (g . v + .5 v^T I_i v), exact loss decrease ex. D > 1e-9: target = max(0, 1 /
/// max(ex / D, .25) - 1) (0 when ex / D >= 1), kappa = .7 kappa + .3 target; else (b6) .7 kappa,
/// (no b6) unchanged.
inline double damp_update(double kappa, double D, double ex, bool b6) {
    if (D > 1e-9) {
        const double rho = ex / D;
        const double target = (rho < 1.0) ? std::max(0.0, 1.0 / std::max(rho, 0.25) - 1.0) : 0.0;
        return 0.7 * kappa + 0.3 * target;
    }
    return b6 ? 0.7 * kappa : kappa;
}

/// Python's round() (half to even) of a non-negative double.
inline double round_even(double x) noexcept {
    return std::nearbyint(x);
}

// ---------------------------------------------------------------------------------------------
// One tree's leaves (coupled_eb_leaves_r6).

struct LeafInput {
    std::size_t n = 0U;
    std::size_t K = 0U;
    const double* P = nullptr;           // class-major softmax at the round's start
    const double* y = nullptr;           // labels 0..K-1
    const double* F = nullptr;           // class-major scores at the round's start
    const std::uint32_t* path = nullptr; // final leaf of each row (< 2^keep)
    std::size_t keep = 0U;               // kept levels
    std::vector<double> q;               // per level: the grower's posterior q_d
    std::vector<char> sandwich;          // per level: binary categorical winner
    const double* V = nullptr;           // K x C split basis (row-major)
    std::size_t C = 0U;
    const std::vector<double>* B = nullptr;  // K x (K-1) Helmert
    const std::vector<double>* pi = nullptr; // population prior (counts + .5) / (n + .5 K)
    double kappa = 0.0;                      // damping (damp)
    const double* w = nullptr;               // the rows' frequency weights (nullptr = unit; #58)
    int n_threads = 1;
};

/// Raw (unscaled) leaf values, 2^keep x K row-major; q_out: the levels' q after the orthogonal
/// complement check.
inline std::vector<double> tree_leaves(const LeafInput& in, const Config& cfg,
                                       std::vector<double>& q_out) {
    const std::size_t n = in.n;
    const std::size_t K = in.K;
    const std::size_t m = K - 1U;
    const std::size_t keep = in.keep;
    ClassFrame cf;
    cf.build(n, K, in.P, in.y, in.w, in.n_threads);
    const double* w = in.w;
    const double us = cf.us();
    const double Lrow = cf.lrow();
    q_out = in.q;
    // Per-level partitions: parent id = path >> (keep - d), bit = (path >> (keep - 1 - d)) & 1.
    std::vector<std::vector<std::uint32_t>> lid(keep, std::vector<std::uint32_t>(n));
    std::vector<std::vector<std::uint8_t>> gor(keep, std::vector<std::uint8_t>(n));
    for (std::size_t d = 0; d < keep; ++d) {
        for (std::size_t i = 0; i < n; ++i) {
            lid[d][i] = in.path[i] >> (keep - d);
            gor[d][i] = static_cast<std::uint8_t>((in.path[i] >> (keep - 1U - d)) & 1U);
        }
    }
    // The orthogonal complement of the split basis (C < K - 1).
    if (keep > 0U && in.C < m && in.V != nullptr) {
        const std::vector<double>& B = *in.B;
        std::vector<double> QV(m * in.C, 0.0); // B^T V
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t c = 0; c < in.C; ++c) {
                double s = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    s += B[k * m + a] * in.V[k * in.C + c];
                }
                QV[a * in.C + c] = s;
            }
        }
        std::vector<double> Pp(m * m, 0.0);
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
                double s = (a == b) ? 1.0 : 0.0;
                for (std::size_t c = 0; c < in.C; ++c) {
                    s -= QV[a * in.C + c] * QV[b * in.C + c];
                }
                Pp[a * m + b] = s;
            }
        }
        std::vector<double> ew;
        std::vector<double> eU;
        eigh(m, Pp, ew, eU);
        const std::size_t cp = m - in.C;
        std::vector<double> Wp(K * cp, 0.0);
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t j = 0; j < cp; ++j) {
                double s = 0.0;
                for (std::size_t a = 0; a < m; ++a) {
                    s += B[k * m + a] * eU[a * m + (m - 1U - j)];
                }
                Wp[k * cp + j] = s;
            }
        }
        ProjStats fp = proj_frame(n, K, in.P, in.y, Wp.data(), cp, in.n_threads);
        fp.w = w;
        for (std::size_t d = 0; d < keep; ++d) {
            bool has = false;
            const double u = partition_u(fp, n, lid[d].data(), gor[d].data(), std::size_t{1} << d,
                                         in.sandwich[d] != 0, has);
            if (has && cfg.orthev) {
                const double lbf = (u > 1.0) ? u - 1.0 - detm::log_det(u) : 0.0;
                const double q = q_out[d];
                q_out[d] = (lbf >= 700.0) ? ((q > 0.0) ? 1.0 : 0.0)
                                          : q / (q + (1.0 - q) * detm::exp_det(-lbf));
            } else if (has) {
                const double qo = exp_brd::sbb_q(u, 1.0);
                q_out[d] = 1.0 - (1.0 - q_out[d]) * (1.0 - qo);
            }
        }
    }
    // Root variance.
    std::vector<std::uint32_t> zero(n, 0U);
    const std::vector<double> phi0 = class_phi(cf, zero.data(), 1U, cfg.freeze, in.n_threads);
    std::vector<double> e0(K);
    std::vector<double> W0(K);
    std::vector<double> df0(K);
    std::vector<double> nu0(K);
    for (std::size_t k = 0; k < K; ++k) {
        double G0 = 0.0;
        double H0 = 0.0;
        double n0 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            G0 += wt(w, i) * cf.G[k * n + i];
            H0 += wt(w, i) * cf.H[k * n + i];
            n0 += wt(w, i);
        }
        const double U0 = H0 * us;
        const double L0 = n0 * Lrow;
        const double T0 = sc2(G0, H0, L0, 1.0);
        W0[k] = sec(G0, H0, L0, 1.0);
        nu0[k] = U0 * phi0[k] / std::max(H0, 1e-12);
        const double df = -std::expm1(-std::max(U0, 0.0));
        e0[k] = T0 - df * nu0[k];
        df0[k] = std::max(df, 1e-6);
    }
    const std::vector<double> tau_root = pool_tau(e0, W0, df0, nu0, cfg.freeze);
    std::vector<double> lt_m2(keep * K, 0.0); // level-major
    std::vector<double> lt_i2(keep * K, 0.0);
    for (std::size_t d = 0; d < keep; ++d) {
        const ClassComp rc = raw_class_components(
            cf, lid[d].data(), gor[d].data(), std::size_t{1} << d, in.sandwich[d] != 0, cfg.freeze,
            in.n_threads);
        const std::vector<double> tm = pool_tau(rc.e_m, rc.W_m, rc.df_m, rc.nu_u, cfg.freeze);
        const std::vector<double> ti = pool_tau(rc.e_i, rc.W_i, rc.df_i, rc.nu_u, cfg.freeze);
        for (std::size_t k = 0; k < K; ++k) {
            lt_m2[d * K + k] = q_out[d] * tm[k];
            lt_i2[d * K + k] = q_out[d] * ti[k];
            if (exp_v41::cfg().ti_set) { // MITER_EXP_V41=ti=X (research)
                lt_i2[d * K + k] *= exp_v41::cfg().ti;
            }
        }
    }
    const std::size_t Lf = std::size_t{1} << keep;
    std::vector<double> raw(Lf * K, 0.0);
    if (keep == 0U) {
        bool all_np = true;
        for (const double t : tau_root) {
            all_np = all_np && !(t > 0.0);
        }
        if (all_np) {
            return raw;
        }
    }
    std::vector<double> leaf_c(Lf, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        leaf_c[in.path[i]] += wt(w, i);
    }
    const std::vector<double> phi_f = class_phi(cf, in.path, Lf, cfg.freeze, in.n_threads);
    std::vector<double> lg(Lf * K, 0.0); // leaf-major
    std::vector<double> lh(Lf * K, 0.0);
    const bool par_k_f = exp_fast::cfg().light && in.n_threads > 1 && n * K >= 16384U;
    static_cast<void>(par_k_f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(in.n_threads) if (par_k_f)
#endif
    for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(K); ++ks) {
        const auto k = static_cast<std::size_t>(ks);
        for (std::size_t i = 0; i < n; ++i) {
            lg[in.path[i] * K + k] += wt(w, i) * cf.G[k * n + i];
            lh[in.path[i] * K + k] += wt(w, i) * cf.H[k * n + i];
        }
    }
    std::vector<double> pm(Lf * K);
    std::vector<double> pp(Lf * K);
    std::vector<double> post(Lf * K);
#ifdef _OPENMP
#pragma omp parallel num_threads(in.n_threads) if (par_k_f)
#endif
    {
        std::vector<double> G(Lf);
        std::vector<double> H(Lf);
        std::vector<double> He(Lf);
        std::vector<double> ph(Lf);
        std::vector<double> tm(std::max<std::size_t>(keep, 1U));
        std::vector<double> ti(std::max<std::size_t>(keep, 1U));
        std::vector<double> a(Lf);
        std::vector<double> b(Lf);
        std::vector<double> c(Lf);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (std::ptrdiff_t ks = 0; ks < static_cast<std::ptrdiff_t>(K); ++ks) {
            const auto k = static_cast<std::size_t>(ks);
            for (std::size_t l = 0; l < Lf; ++l) {
                G[l] = lg[l * K + k];
                H[l] = lh[l * K + k];
                const double lu = H[l] * us;
                He[l] = sec(G[l], H[l], leaf_c[l] * Lrow, 1.0);
                const double wd = (H[l] > 0.0 && lu > 0.0) ? lu / std::max(H[l], 1e-30) : 1.0;
                ph[l] = wd * phi_f[k];
            }
            for (std::size_t d = 0; d < keep; ++d) {
                tm[d] = lt_m2[d * K + k];
                ti[d] = lt_i2[d * K + k];
            }
            exp_brd::tree_posterior(keep, G.data(), H.data(), He.data(), ph.data(), leaf_c.data(),
                                    0.0, 0.0, tau_root[k], tm.data(), ti.data(), a.data(), b.data(),
                                    c.data(), cfg.ipi ? 1 : 2);
            for (std::size_t l = 0; l < Lf; ++l) {
                double pmv = a[l];
                double ppv = b[l];
                double pov = c[l];
                if (!cfg.ipi) {
                    const bool valid = H[l] > 0.0 && ph[l] > 0.0 && He[l] > 0.0 && leaf_c[l] > 0.0;
                    const double lam_obs = valid ? He[l] / ph[l] : 0.0;
                    const double eta = valid ? -G[l] / ph[l] : 0.0;
                    const double lu =
                        valid ? (exp_stat_hp::cfg().on ? exp_stat_hp::cfg().cunit : 1.0) *
                                    lam_obs / std::max(leaf_c[l], 1.0)
                              : 0.0;
                    const bool fin = std::isfinite(b[l]);
                    const double ppf = fin ? b[l] : 0.0;
                    const double ppt = fin ? ppf + lu : std::numeric_limits<double>::infinity();
                    pmv = (fin && ppt > 0.0) ? ppf * a[l] / std::max(ppt, 1e-30) : 0.0;
                    ppv = ppt;
                    const double tp = ppt + lam_obs;
                    pov = (valid && std::isfinite(tp) && tp > 0.0)
                              ? (ppf * a[l] + eta) / std::max(tp, 1e-30)
                              : 0.0;
                }
                pm[l * K + k] = pmv;
                pp[l * K + k] = ppv;
                post[l * K + k] = pov;
            }
        }
    }
    // Rows per leaf (stable order).
    std::vector<std::size_t> start(Lf + 1U, 0U);
    for (std::size_t i = 0; i < n; ++i) {
        ++start[in.path[i] + 1U];
    }
    for (std::size_t l = 0; l < Lf; ++l) {
        start[l + 1U] += start[l];
    }
    std::vector<std::size_t> order(n);
    {
        std::vector<std::size_t> fill(start.begin(), start.end() - 1);
        for (std::size_t i = 0; i < n; ++i) {
            order[fill[in.path[i]]++] = i;
        }
    }
    std::vector<double> Ipi(K * K, 0.0);
    if (cfg.ipi) {
        const double cu = exp_stat_hp::cfg().on ? exp_stat_hp::cfg().cunit : 1.0;
        const std::vector<double>& pi = *in.pi;
        for (std::size_t a = 0; a < K; ++a) {
            for (std::size_t b = 0; b < K; ++b) {
                Ipi[a * K + b] = cu * (((a == b) ? pi[a] : 0.0) - pi[a] * pi[b]);
            }
        }
    }
    const bool use_kappa = cfg.damp && in.kappa > 1e-6;
    const bool light_par = exp_fast::cfg().light && in.n_threads > 1 && n * K >= 16384U;
    static_cast<void>(light_par);
#ifdef _OPENMP
#pragma omp parallel num_threads(in.n_threads) if (light_par)
#endif
    {
        std::vector<double> Fl;
        std::vector<double> wl;
        std::vector<std::uint32_t> yl;
        std::vector<double> Qx(K * K);
        std::vector<double> Ppb(K);
        std::vector<double> mv(K);
        std::vector<double> ps(use_kappa ? K : 0U);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (std::ptrdiff_t ls = 0; ls < static_cast<std::ptrdiff_t>(Lf); ++ls) {
            const auto l = static_cast<std::size_t>(ls);
            if (!(leaf_c[l] > 0.0)) {
                continue;
            }
            bool any_fin = false;
            for (std::size_t k = 0; k < K; ++k) {
                any_fin = any_fin || std::isfinite(pp[l * K + k]);
            }
            if (!any_fin) {
                double mean = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    mean += post[l * K + k];
                }
                mean /= static_cast<double>(K);
                for (std::size_t k = 0; k < K; ++k) {
                    raw[l * K + k] = post[l * K + k] - mean;
                }
                continue;
            }
            const std::size_t nl = start[l + 1U] - start[l];
            Fl.assign(nl * K, 0.0);
            yl.assign(nl, 0U);
            wl.assign((w != nullptr) ? nl : 0U, 0.0);
            for (std::size_t r = 0; r < nl; ++r) {
                const std::size_t i = order[start[l] + r];
                for (std::size_t k = 0; k < K; ++k) {
                    Fl[r * K + k] = in.F[k * n + i];
                }
                yl[r] = static_cast<std::uint32_t>(in.y[i]);
                if (w != nullptr) {
                    wl[r] = w[i];
                }
            }
            double mean = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                const bool fin = std::isfinite(pp[l * K + k]);
                const double H = lh[l * K + k];
                const double wd = H * us / std::max(H, 1e-30);
                Ppb[k] = fin ? wd * phi_f[k] * pp[l * K + k] : std::numeric_limits<double>::infinity();
                mv[k] = fin ? pm[l * K + k] : post[l * K + k];
                mean += mv[k];
            }
            mean /= static_cast<double>(K);
            for (double& v : mv) {
                v -= mean;
            }
            Qx = Ipi;
            if (use_kappa) {
                std::fill(ps.begin(), ps.end(), 0.0);
                for (std::size_t r = 0; r < nl; ++r) {
                    const std::size_t i = order[start[l] + r];
                    for (std::size_t a = 0; a < K; ++a) {
                        const double pa = wt(w, i) * in.P[a * n + i];
                        ps[a] += pa;
                        for (std::size_t b = 0; b < K; ++b) {
                            Qx[a * K + b] -= in.kappa * pa * in.P[b * n + i];
                        }
                    }
                }
                for (std::size_t a = 0; a < K; ++a) {
                    Qx[a * K + a] += in.kappa * ps[a];
                }
            }
            const std::vector<double> dl =
                solve_map_coupled(nl, K, Fl.data(), yl.data(), Ppb.data(), mv.data(), Qx.data(), *in.B,
                                  25, wl.empty() ? nullptr : wl.data());
            for (std::size_t k = 0; k < K; ++k) {
                raw[l * K + k] = dl[k];
            }
        }
    }
    return raw;
}

/// The B6 probe of a tree's unscaled update v_i = raw[path_i]: predicted gain D = -sum_i (g_i . v_i
/// + .5 (sum_k p v^2 - (sum_k p v)^2)) and the exact training loss decrease at F + v.
inline void damp_probe(std::size_t n, std::size_t K, const double* P, const double* y,
                       const double* F, const std::uint32_t* path, const std::vector<double>& raw,
                       double& D, double& ex, const double* w = nullptr) {
    double gdot = 0.0;
    double quad = 0.0;
    double l_old = 0.0;
    double l_new = 0.0;
    const bool light = exp_fast::cfg().light;
    if (light && K <= 64U) {
        double f0_arr[64];
        double f1_arr[64];
        double e0_arr[64];
        double e1_arr[64];
        for (std::size_t i = 0; i < n; ++i) {
            const double* v = raw.data() + static_cast<std::size_t>(path[i]) * K;
            const auto yi = static_cast<std::size_t>(y[i]);
            const double wi = wt(w, i);
            double pv = 0.0;
            double pv2 = 0.0;
            double mx0 = -std::numeric_limits<double>::infinity();
            double mx1 = mx0;
            for (std::size_t k = 0; k < K; ++k) {
                const double fk = F[k * n + i];
                const double fk1 = fk + v[k];
                f0_arr[k] = fk;
                f1_arr[k] = fk1;
                const double p = P[k * n + i];
                gdot += wi * (p - ((k == yi) ? 1.0 : 0.0)) * v[k];
                pv += p * v[k];
                pv2 += p * v[k] * v[k];
                mx0 = std::max(mx0, fk);
                mx1 = std::max(mx1, fk1);
            }
            quad += wi * (pv2 - pv * pv);
            const double s0 = simd_math::exp_det_shifted_sum(f0_arr, nullptr, mx0, e0_arr, K);
            const double s1 = simd_math::exp_det_shifted_sum(f1_arr, nullptr, mx1, e1_arr, K);
            l_old += wi * (mx0 + detm::log_det(s0) - f0_arr[yi]);
            l_new += wi * (mx1 + detm::log_det(s1) - f1_arr[yi]);
        }
        D = -gdot - 0.5 * quad;
        ex = l_old - l_new;
        return;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double* v = raw.data() + static_cast<std::size_t>(path[i]) * K;
        const auto yi = static_cast<std::size_t>(y[i]);
        const double wi = wt(w, i);
        double pv = 0.0;
        double pv2 = 0.0;
        double mx0 = -std::numeric_limits<double>::infinity();
        double mx1 = mx0;
        for (std::size_t k = 0; k < K; ++k) {
            const double p = P[k * n + i];
            gdot += wi * (p - ((k == yi) ? 1.0 : 0.0)) * v[k];
            pv += p * v[k];
            pv2 += p * v[k] * v[k];
            mx0 = std::max(mx0, F[k * n + i]);
            mx1 = std::max(mx1, F[k * n + i] + v[k]);
        }
        quad += wi * (pv2 - pv * pv);
        double s0 = 0.0;
        double s1 = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            s0 += detm::exp_det(F[k * n + i] - mx0);
            s1 += detm::exp_det(F[k * n + i] + v[k] - mx1);
        }
        l_old += wi * (mx0 + detm::log_det(s0) - F[yi * n + i]);
        l_new += wi * (mx1 + detm::log_det(s1) - (F[yi * n + i] + v[yi]));
    }
    D = -gdot - 0.5 * quad;
    ex = l_old - l_new;
}

} // namespace miter::exp_mcr6
