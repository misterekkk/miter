#pragma once

// Experimental variants of shared multiclass trees (exp/mc-algo2, notes/mc_one_system/PREREG_2.md).
// Each is behind its own environment switch, read once per fit; unset or "0" = today's algorithm,
// bit for bit.
//   MITER_EXP_SH_HW=1     split search on the sketch with hessian weights
//                         h~_i = sum_k v_k^2 h_ik / sum_k v_k^2 instead of unit hessians.
//   MITER_EXP_SH_ORTHO=1  sketch directions cycle through a random orthonormal basis of the
//                         zero-sum subspace (re-drawn every K - 1 rounds) instead of i.i.d. N(0,
//                         I).
//   MITER_EXP_SH_FH=1     full-Hessian Newton leaves: (sum_i w_i (diag p_i - p_i p_i^T) + lambda I)
//   v
//                         = -G per leaf (Cholesky), K <= kFullHessianMaxClasses; diagonal above.
//   MITER_EXP_SH_TB=m     tree-budget stopping for shared fits: patience x K rounds and the round
//                         cap x min(K, m) (m >= 1; "1" changes only the patience).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "core/rng.hpp"

namespace miter {

/// Largest K that gets full-Hessian leaves under MITER_EXP_SH_FH (Cholesky of a K x K matrix per
/// leaf); larger K keeps the diagonal step.
inline constexpr std::size_t kFullHessianMaxClasses = 16U;

struct SharedMulticlassExp {
    bool hw = false;
    bool ortho = false;
    bool fh = false;
    int tb = 0; // 0 = off; else the largest multiplier of the round cap
};

namespace detail {
inline int env_int(const char* name) {
    const char* v = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
    if (v == nullptr || *v == '\0') {
        return 0;
    }
    const long x = std::strtol(v, nullptr, 10);
    return (x < 0) ? 0 : (x > 1000000L ? 1000000 : static_cast<int>(x));
}
} // namespace detail

inline SharedMulticlassExp shared_multiclass_exp_from_env() {
    SharedMulticlassExp e;
    e.hw = detail::env_int("MITER_EXP_SH_HW") != 0;
    e.ortho = detail::env_int("MITER_EXP_SH_ORTHO") != 0;
    e.fh = detail::env_int("MITER_EXP_SH_FH") != 0;
    e.tb = detail::env_int("MITER_EXP_SH_TB");
    return e;
}

/// Solves A x = b for a symmetric positive definite K x K matrix A (row-major; its lower triangle
/// is overwritten by the Cholesky factor L, A = L L^T). Returns false, leaving x unspecified, when
/// a pivot is not positive and finite (A not numerically SPD).
inline bool cholesky_solve_spd(double* A, const double* b, double* x, std::size_t K) noexcept {
    for (std::size_t j = 0U; j < K; ++j) {
        double d = A[j * K + j];
        for (std::size_t m = 0U; m < j; ++m) {
            d -= A[j * K + m] * A[j * K + m];
        }
        if (!(d > 0.0) || !std::isfinite(d)) {
            return false;
        }
        const double ljj = std::sqrt(d);
        A[j * K + j] = ljj;
        for (std::size_t i = j + 1U; i < K; ++i) {
            double s = A[i * K + j];
            for (std::size_t m = 0U; m < j; ++m) {
                s -= A[i * K + m] * A[j * K + m];
            }
            A[i * K + j] = s / ljj;
        }
    }
    // L z = b, then L^T x = z.
    for (std::size_t i = 0U; i < K; ++i) {
        double s = b[i];
        for (std::size_t m = 0U; m < i; ++m) {
            s -= A[i * K + m] * x[m];
        }
        x[i] = s / A[i * K + i];
    }
    for (std::size_t ii = K; ii-- > 0U;) {
        double s = x[ii];
        for (std::size_t m = ii + 1U; m < K; ++m) {
            s -= A[m * K + ii] * x[m];
        }
        x[ii] = s / A[ii * K + ii];
    }
    return true;
}

/// Full-Hessian Newton step of one leaf: x = -(S + lambda I)^-1 G, where S (K x K, row-major,
/// symmetric) is the leaf's sum of w_i (diag p_i - p_i p_i^T). `work` holds K * K doubles. Returns
/// false when the system is not SPD (e.g. lambda <= 0 with a singular S); x is unspecified then.
inline bool full_hessian_newton_step(const double* S, const double* G, double lambda, std::size_t K,
                                     double* work, double* x) noexcept {
    for (std::size_t i = 0U; i < K * K; ++i) {
        work[i] = S[i];
    }
    double b[kFullHessianMaxClasses];
    for (std::size_t k = 0U; k < K; ++k) {
        work[k * K + k] += lambda;
        b[k] = -G[k];
    }
    return cholesky_solve_spd(work, b, x, K);
}

/// SH_ORTHO: column `j` (0 <= j < K - 1) of a random orthonormal basis of the zero-sum subspace
/// of R^K, drawn from (seed, block). The basis: K - 1 Gaussian vectors, each centred (projected on
/// the zero-sum subspace) and Gram-Schmidt orthonormalized. Scaled by sqrt(K - 1) so that its
/// squared norm matches the zero-sum part of today's N(0, I) direction in expectation. `basis`
/// holds K * (K - 1) doubles.
inline void ortho_sketch_direction(std::uint64_t seed, std::uint64_t block, std::uint64_t purpose,
                                   std::size_t K, std::size_t j, double* basis, double* v) {
    const std::size_t m = K - 1U;
    CounterRng rng(seed, block, 0U, 0U, purpose);
    for (std::size_t c = 0U; c < m; ++c) {
        double* col = basis + c * K;
        for (;;) {
            double mean = 0.0;
            for (std::size_t k = 0U; k < K; ++k) {
                col[k] = rng.next_normal();
                mean += col[k];
            }
            mean /= static_cast<double>(K);
            for (std::size_t k = 0U; k < K; ++k) {
                col[k] -= mean;
            }
            // Modified Gram-Schmidt, twice for stability.
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t c2 = 0U; c2 < c; ++c2) {
                    const double* q = basis + c2 * K;
                    double dot = 0.0;
                    for (std::size_t k = 0U; k < K; ++k) {
                        dot += q[k] * col[k];
                    }
                    for (std::size_t k = 0U; k < K; ++k) {
                        col[k] -= dot * q[k];
                    }
                }
            }
            double nrm = 0.0;
            for (std::size_t k = 0U; k < K; ++k) {
                nrm += col[k] * col[k];
            }
            nrm = std::sqrt(nrm);
            if (nrm > 1e-8) {
                for (std::size_t k = 0U; k < K; ++k) {
                    col[k] /= nrm;
                }
                break;
            }
        }
    }
    const double scale = std::sqrt(static_cast<double>(m));
    const double* q = basis + j * K;
    for (std::size_t k = 0U; k < K; ++k) {
        v[k] = scale * q[k];
    }
}

} // namespace miter
