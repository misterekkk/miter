// MITER_EXP_BRD=obl (research switch, off by default): the BRD v2.1 whitened oblique direction
// (notes/gemini_brd_v22/REPORT.md, "C++ OBL recommendation"), with exact integer projections.
//
// A candidate's random direction u ~ N(0, I_k) on k picked features is shaped in the unit-SD space
// of their codes, z_j = (c_j - mean_j) / sd_j (NaN rows: 0), by the inverse square root of their
// correlation: w = V diag(max(lambda, 1e-4)^(-1/2)) V^T u with (V, lambda) = eig(R_S + eps I),
// eps = 1e-3, then ||w|| = 1 (u when ||w|| < 1e-15). On the codes w . z = sum (w_j / sd_j) c_j + a
// constant, so the code-space weights are w_j / sd_j (the q16 codes are the 32 x IQR-fenced column
// on a fixed span, so sd_j of the codes is the fenced column's SD over span / 65534); they go
// through quantize_oblique_weights and the existing int64 projection of the codes. Rows with equal
// codes therefore get equal projections: no float projection decides a route.
// The projection's bins are hybrid edges (obl_hybrid_edges): 32 equal-count plus 8 equal-width
// steps over [min, max] of the level's valid projections.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/exp_fast.hpp"
#include "core/oblique.hpp"

namespace miter::exp_obl {

inline constexpr double kWhitenEps = 1e-3;
inline constexpr double kEigenFloor = 1e-4;
inline constexpr int kHybridNq = 32;
inline constexpr int kHybridNw = 8;
inline constexpr std::size_t kMaxCorrFeatures = 2048; // full matrix up to this many features
inline constexpr std::size_t kMaxZCells = 20000000;   // centred z columns kept up to this size

/// Eigen-decomposition of a symmetric k x k matrix (k <= 3, row-major A) by cyclic Jacobi
/// rotations: A = V diag(lam) V^T, V's columns the eigenvectors (row-major V[i * k + j]).
inline void sym_eigen_small(const double* A, int k, double* lam, double* V) noexcept {
    double a[9];
    for (int i = 0; i < k * k; ++i) {
        a[i] = A[i];
    }
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            V[i * k + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (int i = 0; i < k; ++i) {
            diag += a[i * k + i] * a[i * k + i];
            for (int j = i + 1; j < k; ++j) {
                off += a[i * k + j] * a[i * k + j];
            }
        }
        if (!(off > 1e-30 * diag)) {
            break;
        }
        for (int p = 0; p < k; ++p) {
            for (int q = p + 1; q < k; ++q) {
                const double apq = a[p * k + q];
                if (apq == 0.0) {
                    continue;
                }
                const double theta = (a[q * k + q] - a[p * k + p]) / (2.0 * apq);
                const double t = ((theta >= 0.0) ? 1.0 : -1.0) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int r = 0; r < k; ++r) {
                    const double arp = a[r * k + p];
                    const double arq = a[r * k + q];
                    a[r * k + p] = c * arp - s * arq;
                    a[r * k + q] = s * arp + c * arq;
                }
                for (int r = 0; r < k; ++r) {
                    const double apr = a[p * k + r];
                    const double aqr = a[q * k + r];
                    a[p * k + r] = c * apr - s * aqr;
                    a[q * k + r] = s * apr + c * aqr;
                }
                for (int r = 0; r < k; ++r) {
                    const double vrp = V[r * k + p];
                    const double vrq = V[r * k + q];
                    V[r * k + p] = c * vrp - s * vrq;
                    V[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < k; ++i) {
        lam[i] = a[i * k + i];
    }
}

/// The whitened unit direction of u (k <= 3) under the correlation R (row-major k x k):
/// V diag(max(lambda, floor)^(-1/2)) V^T u for eig(R + eps I), normalised; u itself (normalised
/// as the prototype does not) only when that norm is below 1e-15.
inline void whiten_direction(const double* R, const double* u, int k, double eps, double floor,
                             double* w) noexcept {
    double A[9];
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            A[i * k + j] = R[i * k + j] + ((i == j) ? eps : 0.0);
        }
    }
    double lam[3];
    double V[9];
    sym_eigen_small(A, k, lam, V);
    double y[3] = {};
    for (int j = 0; j < k; ++j) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
            s += V[i * k + j] * u[i];
        }
        y[j] = s / std::sqrt(std::max(lam[j], floor));
    }
    double nrm = 0.0;
    for (int i = 0; i < k; ++i) {
        double s = 0.0;
        for (int j = 0; j < k; ++j) {
            s += V[i * k + j] * y[j];
        }
        w[i] = s;
        nrm += s * s;
    }
    nrm = std::sqrt(nrm);
    if (nrm > 1e-15) {
        for (int i = 0; i < k; ++i) {
            w[i] /= nrm;
        }
    } else {
        for (int i = 0; i < k; ++i) {
            w[i] = u[i];
        }
    }
}

/// The oblique candidate's code-space weights (AUDIT_W23 P-3.1): u whitened in the unit-SD space of
/// the k picked codes (correlation R, whiten_direction with kWhitenEps / kEigenFloor), then moved
/// to the code scale, w_q / sd_q (sd_q: the q-th picked code's SD).
inline void code_weights(const double* R, const double* u, int k, const double* sd,
                         double* w) noexcept {
    double wz[3];
    const double eps = exp_fast::cfg().obl05 ? 0.05 : kWhitenEps;
    whiten_direction(R, u, k, eps, kEigenFloor, wz);
    for (int q = 0; q < k; ++q) {
        w[q] = wz[q] / sd[q];
    }
}

/// Hybrid edges of nv valid projections (sorted in place): the values at the n_q equal-count
/// positions (i v) / n_q, i = 1..n_q-1, and the smallest values at or above the n_w equal-width
/// steps min + i (max - min) / n_w, i = 1..n_w-1, kept when above the minimum, strictly increasing
/// (the prototype's oblique_hybrid_edges on exact integers). qe gets them, padded to 64 entries
/// with max + 1 (the bin of p is then the number of edges <= p, oblique_qbin_index64). Returns the
/// number of edges (0: one value only).
inline std::size_t obl_hybrid_edges(std::int64_t* vals, std::size_t nv, std::int64_t* qe,
                                    std::size_t qe_size) noexcept {
    std::sort(vals, vals + nv);
    std::size_t ne = 0U;
    if (nv >= 2U && vals[0] < vals[nv - 1U]) {
        std::size_t idx[kHybridNq + kHybridNw];
        std::size_t ni = 0U;
        for (int i = 1; i < kHybridNq; ++i) {
            idx[ni++] = (static_cast<std::size_t>(i) * nv) / static_cast<std::size_t>(kHybridNq);
        }
        const double lo = static_cast<double>(vals[0]);
        const double span = static_cast<double>(vals[nv - 1U]) - lo;
        for (int i = 1; i < kHybridNw; ++i) {
            const double ew = lo + (static_cast<double>(i) / static_cast<double>(kHybridNw)) * span;
            // searchsorted(side="left"): the first value >= ew.
            std::size_t a = 0U;
            std::size_t b = nv;
            while (a < b) {
                const std::size_t mid = a + (b - a) / 2U;
                if (static_cast<double>(vals[mid]) < ew) {
                    a = mid + 1U;
                } else {
                    b = mid;
                }
            }
            idx[ni++] = a;
        }
        std::sort(idx, idx + ni);
        std::int64_t last = vals[0];
        for (std::size_t i = 0; i < ni; ++i) {
            if (idx[i] == 0U || idx[i] >= nv) {
                continue;
            }
            const std::int64_t v = vals[idx[i]];
            if (v > last && ne + 1U < qe_size) {
                qe[ne++] = v;
                last = v;
            }
        }
    }
    const std::int64_t pad = (nv >= 1U) ? vals[nv - 1U] + 1 : 0;
    for (std::size_t i = ne; i < qe_size; ++i) {
        qe[i] = pad;
    }
    return ne;
}

/// obl_hybrid_edges without the sort (AUDIT_W23 P-2): the same edges in O(nv). The 31
/// equal-count values are order statistics found by oblique_radix_select (as the OBL_QBINS path);
/// the 7 equal-width values are "the smallest value >= the step" (what searchsorted(side="left") on
/// the sorted array returns), found in one pass. The old routine keeps vals[idx] for idx > 0 in
/// increasing idx order and drops values <= the previous one; on sorted values that is the distinct
/// values of {vals[idx]} above vmin, ascending, which sorting the <= 38 candidates and dropping
/// repeats gives too. `vals` (nv >= 1 values in [vmin, vmax]) is reordered; `tmp` is scratch of nv.
inline std::size_t obl_hybrid_edges_unsorted(std::int64_t* vals, std::int64_t* tmp, std::size_t nv,
                                             std::int64_t vmin, std::int64_t vmax, std::int64_t* qe,
                                             std::size_t qe_size) noexcept {
    std::size_t ne = 0U;
    if (nv >= 2U && vmin < vmax) {
        constexpr std::size_t kNe = kHybridNq - 1;
        constexpr std::size_t kNw = kHybridNw - 1;
        std::int64_t cand[kNe + kNw];
        std::size_t nc = 0U;
        double ew[kNw];
        std::int64_t ewmin[kNw];
        const double lo = static_cast<double>(vmin);
        const double span = static_cast<double>(vmax) - lo;
        for (std::size_t i = 0; i < kNw; ++i) {
            ew[i] = lo + (static_cast<double>(i + 1U) / static_cast<double>(kHybridNw)) * span;
            ewmin[i] = vmax; // vmax >= every step
        }
        for (std::size_t r = 0; r < nv; ++r) {
            const std::int64_t v = vals[r];
            const auto dv = static_cast<double>(v);
            for (std::size_t i = 0; i < kNw; ++i) {
                if (dv >= ew[i] && v < ewmin[i]) {
                    ewmin[i] = v;
                }
            }
        }
        for (std::size_t i = 0; i < kNw; ++i) {
            cand[nc++] = ewmin[i];
        }
        std::size_t ranks[kNe];
        for (std::size_t i = 0; i < kNe; ++i) {
            ranks[i] = ((i + 1U) * nv) / static_cast<std::size_t>(kHybridNq);
        }
        const auto width =
            static_cast<unsigned>(std::bit_width(static_cast<std::uint64_t>(vmax - vmin)));
        oblique_radix_select(vals, tmp, nv, 0U, ranks, 0U, kNe, vmin,
                             (width > 8U) ? width - 8U : 0U);
        for (std::size_t i = 0; i < kNe; ++i) {
            if (ranks[i] > 0U) {
                cand[nc++] = vals[ranks[i]];
            }
        }
        std::sort(cand, cand + nc);
        std::int64_t last = vmin;
        for (std::size_t i = 0; i < nc; ++i) {
            if (cand[i] > last && ne + 1U < qe_size) {
                qe[ne++] = cand[i];
                last = cand[i];
            }
        }
    }
    const std::int64_t pad = (nv >= 1U) ? vmax + 1 : 0;
    for (std::size_t i = ne; i < qe_size; ++i) {
        qe[i] = pad;
    }
    return ne;
}

/// MITER_EXP_BRD=obledge (brd-speed fix 2): the hybrid edges' input reduced to a systematic sample
/// of at most kEdgeSample values: every ceil(nv / kEdgeSample)-th value in row order, kept in
/// place at the front of `vals`. Returns the sample size (nv when nv <= kEdgeSample). Only the
/// edges come from the sample; the caller bins and scores every row. vmin / vmax stay the full
/// range's (the equal-width steps span all rows).
inline constexpr std::size_t kEdgeSample = 2048U;
inline std::size_t obl_edge_sample(std::int64_t* vals, std::size_t nv) noexcept {
    if (nv <= kEdgeSample) {
        return nv;
    }
    const std::size_t stride = (nv + kEdgeSample - 1U) / kEdgeSample;
    std::size_t ns = 0U;
    for (std::size_t i = 0U; i < nv; i += stride) {
        vals[ns++] = vals[i];
    }
    return ns;
}

/// MITER_EXP_BRD=oblraw: per numeric index, the raw column (nullptr: the codes) and its linear
/// code map u = (x - lo) * scale (+ the 0.5 rounding and the clip at 0 / 65534), so a raw value x
/// sits at code c = (x - lo) * scale - 32768 on the signed code scale.
struct WhitenRaw {
    std::vector<const double*> col;
    std::vector<double> lo;
    std::vector<double> scale;
};

/// The unit-SD statistics of the eligible numeric features' codes, over the fit's rows (NaN codes
/// left out): mean and population SD per numeric index, and the Pearson correlation of the unit-SD
/// codes with NaN rows at 0 (the prototype's corr_elig), as a full matrix for up to
/// kMaxCorrFeatures features, else per pair on demand.
/// With a WhitenRaw (MITER_EXP_BRD=oblraw), a feature with a raw column gets its moments and its z
/// from the raw floats (no Q16 clip at the 0.01 % / 99.99 % quantiles, no outlier fence); `mean`
/// and `sd` are then those moments mapped onto the code scale ((mu - lo) scale - 32768 and
/// sd_raw scale), so code_weights' w_j / sd_j stays the code-space weight of w . z on the
/// unclipped codes.
struct Whitener {
    bool built = false;
    const std::int16_t* codes = nullptr;
    std::size_t n_rows = 0U;
    std::int16_t nan_code = 0;
    std::vector<double> mean;      // per numeric index (code scale)
    std::vector<double> sd;        // per numeric index, code scale (0: not eligible / constant)
    std::vector<double> norm;      // per numeric index: sqrt(sum (z - zbar)^2)
    std::vector<double> zbar;      // per numeric index: mean of z over all rows (NaN rows 0)
    std::vector<std::int32_t> pos; // numeric index -> row of corr (-1: none)
    std::vector<double> corr;
    std::size_t p = 0U;
    std::vector<double> zc; // centred z columns of the eligible features (empty: too large)
    // MITER_EXP_BRD=oblraw: per numeric index the raw column (nullptr: z from the codes), the raw
    // mean and SD.
    std::vector<const double*> rcol;
    std::vector<double> rmean;
    std::vector<double> rsd;

    void reset() noexcept { built = false; }

    double z_of(std::size_t j, std::int16_t c) const noexcept {
        return (c == nan_code || !(sd[j] > 0.0)) ? 0.0 : (static_cast<double>(c) - mean[j]) / sd[j];
    }

    /// z of row i of numeric index j (raw or code).
    double z_at(std::size_t j, std::size_t i) const noexcept {
        if (!rcol.empty() && rcol[j] != nullptr) {
            const double x = rcol[j][i];
            return (std::isnan(x) || !(rsd[j] > 0.0)) ? 0.0 : (x - rmean[j]) / rsd[j];
        }
        return z_of(j, codes[j * n_rows + i]);
    }

    /// MITER_EXP_BRD=oblnan0: the code at z = 0 (the mean on the code scale, rounded half up and
    /// kept inside the code range, never the NaN code). A NaN input of a projection takes it.
    std::int16_t nan_fill(std::size_t j) const noexcept {
        const double v = std::floor(mean[j] + 0.5);
        const double lo = -32768.0;
        const double hi = static_cast<double>(nan_code) - 1.0;
        return static_cast<std::int16_t>(std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0);
    }

    double pair(std::size_t a, std::size_t b) const noexcept {
        if (a == b) {
            return 1.0;
        }
        double s = 0.0;
        if (!zc.empty() && pos[a] >= 0 && pos[b] >= 0) {
            const double* za = zc.data() + static_cast<std::size_t>(pos[a]) * n_rows;
            const double* zb = zc.data() + static_cast<std::size_t>(pos[b]) * n_rows;
            for (std::size_t i = 0; i < n_rows; ++i) {
                s += za[i] * zb[i];
            }
        } else {
            for (std::size_t i = 0; i < n_rows; ++i) {
                s += (z_at(a, i) - zbar[a]) * (z_at(b, i) - zbar[b]);
            }
        }
        const double d = norm[a] * norm[b];
        return (d > 0.0) ? s / d : 0.0;
    }

    double corr_of(std::size_t a, std::size_t b) const noexcept {
        if (pos[a] >= 0 && pos[b] >= 0 && !corr.empty()) {
            return corr[static_cast<std::size_t>(pos[a]) * p + static_cast<std::size_t>(pos[b])];
        }
        return pair(a, b);
    }

    // n_threads (AUDIT_W23 P-5): the correlation matrix is filled in parallel over its rows; each
    // cell is one serial dot product written by one thread, so every number is the same at any
    // thread count.
    void build(const std::int16_t* codes_col_major, std::size_t n, std::size_t n_num,
               const std::vector<std::uint32_t>& eligible_num, std::int16_t nan, int n_threads = 1,
               const WhitenRaw* raw = nullptr) {
        codes = codes_col_major;
        n_rows = n;
        nan_code = nan;
        mean.assign(n_num, 0.0);
        sd.assign(n_num, 0.0);
        norm.assign(n_num, 0.0);
        zbar.assign(n_num, 0.0);
        pos.assign(n_num, -1);
        rcol.clear();
        rmean.clear();
        rsd.clear();
        if (raw != nullptr) {
            rcol.assign(n_num, nullptr);
            rmean.assign(n_num, 0.0);
            rsd.assign(n_num, 0.0);
        }
        for (const std::uint32_t j : eligible_num) {
            const std::int16_t* c = codes + static_cast<std::size_t>(j) * n;
            const double* x = (raw != nullptr && j < raw->col.size()) ? raw->col[j] : nullptr;
            if (x != nullptr && raw->scale[j] > 0.0) {
                double s = 0.0;
                std::size_t cnt = 0U;
                for (std::size_t i = 0; i < n; ++i) {
                    if (!std::isnan(x[i])) {
                        s += x[i];
                        ++cnt;
                    }
                }
                if (cnt == 0U) {
                    continue;
                }
                const double mu = s / static_cast<double>(cnt);
                double ss = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (!std::isnan(x[i])) {
                        const double d = x[i] - mu;
                        ss += d * d;
                    }
                }
                const double sdv = std::sqrt(ss / static_cast<double>(cnt));
                if (!(sdv * raw->scale[j] > 1e-12) || !std::isfinite(sdv * raw->scale[j])) {
                    continue;
                }
                rcol[j] = x;
                rmean[j] = mu;
                rsd[j] = sdv;
                mean[j] = (mu - raw->lo[j]) * raw->scale[j] - 32768.0;
                sd[j] = sdv * raw->scale[j];
            } else {
                double s = 0.0;
                std::size_t cnt = 0U;
                for (std::size_t i = 0; i < n; ++i) {
                    if (c[i] != nan) {
                        s += static_cast<double>(c[i]);
                        ++cnt;
                    }
                }
                if (cnt == 0U) {
                    continue;
                }
                const double mu = s / static_cast<double>(cnt);
                double ss = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    if (c[i] != nan) {
                        const double d = static_cast<double>(c[i]) - mu;
                        ss += d * d;
                    }
                }
                const double sdv = std::sqrt(ss / static_cast<double>(cnt));
                if (!(sdv > 1e-12)) {
                    continue;
                }
                mean[j] = mu;
                sd[j] = sdv;
            }
            double zs = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                zs += z_at(j, i);
            }
            zbar[j] = zs / static_cast<double>(n);
            double nn = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double d = z_at(j, i) - zbar[j];
                nn += d * d;
            }
            norm[j] = std::sqrt(std::max(nn, 1e-18));
        }
        p = eligible_num.size();
        for (std::size_t e = 0; e < p; ++e) {
            pos[eligible_num[e]] = static_cast<std::int32_t>(e);
        }
        zc.clear();
        if (p * n <= kMaxZCells) {
            zc.resize(p * n);
            for (std::size_t e = 0; e < p; ++e) {
                const std::size_t j = eligible_num[e];
                for (std::size_t i = 0; i < n; ++i) {
                    zc[e * n + i] = z_at(j, i) - zbar[j];
                }
            }
        }
        corr.clear();
        if (p <= kMaxCorrFeatures) {
            corr.assign(p * p, 0.0);
            const int nt = (n_threads > 1 && p >= 8U && p * n >= 65536U) ? n_threads : 1;
            static_cast<void>(nt); // read only by the OpenMP pragma
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
#endif
            for (std::ptrdiff_t as = 0; as < static_cast<std::ptrdiff_t>(p); ++as) {
                const auto a = static_cast<std::size_t>(as);
                corr[a * p + a] = 1.0;
                for (std::size_t b = a + 1U; b < p; ++b) {
                    const double r = pair(eligible_num[a], eligible_num[b]);
                    corr[a * p + b] = r;
                    corr[b * p + a] = r;
                }
            }
        }
        built = true;
    }
};

} // namespace miter::exp_obl
