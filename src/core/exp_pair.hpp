#pragma once

// MITER_EXP_BRD=pair (research switch, off by default): the BRD v2.1 prototype's within-leaf 2-way
// interaction screen (notes/gemini_brd_v2/sim_brd_v2.py walsh_pair_screen, numeric x numeric part;
// notes/miter_v2/PORT_CORE.md piece 4). Each numeric column is cut at its median bin into signs
// m = +-1; in every leaf with >= max(4 min_c, 8) rows and phi_l > 0, a pair (j, k) has the
// centred contrast C = sum g~ m~_j m~_k with the sandwich variance V = max(phi_l sum u m~_j^2
// m~_k^2, sum g~^2 m~_j^2 m~_k^2). Over the s leaves where V > 0: the pooled 1-df statistic
// (sum C)^2 / sum V and the s-df sum C^2 / V. The best pair's U (the smaller p-value of the two,
// times 2) against the bar H(number of pairs) seeds the level with the pair's first column at its
// median bin.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/det_math.hpp"
#include "core/exp_brd.hpp"
#include "core/exp_lookelsewhere.hpp"

namespace miter::exp_pair {

struct Seed {
    bool found = false;
    std::uint32_t feature = 0U; // dataset feature index
    std::uint8_t bin = 0U;      // left iff bin <= this (median bin)
    double u = 0.0;
    double bar = 0.0;
};

/// The screen's columns: per dataset feature, the median bin over the non-NaN rows
/// (int(median), at most num_bins - 2) and the NaN bin (rows there count as m = -1).
struct Columns {
    std::vector<std::uint32_t> feature;
    std::vector<std::uint8_t> med;
    std::vector<std::uint8_t> nan_bin;
    const void* key = nullptr;
    std::size_t key_n = 0U;
};

/// The prototype's per-column median bin of integer bins b (np.median then int()).
inline std::uint8_t median_bin(std::vector<std::uint32_t>& counts, std::size_t n_valid,
                               std::uint32_t num_bins) noexcept {
    // Order statistics n_valid/2 (and n_valid/2 - 1 for even n) from the bin counts.
    const auto kth = [&](std::size_t k) {
        std::size_t acc = 0U;
        for (std::uint32_t b = 0; b < counts.size(); ++b) {
            acc += counts[b];
            if (acc > k) {
                return b;
            }
        }
        return static_cast<std::uint32_t>(counts.size() - 1U);
    };
    std::uint32_t mb = 0U;
    if ((n_valid % 2U) == 1U) {
        mb = kth(n_valid / 2U);
    } else {
        const std::uint32_t a = kth(n_valid / 2U - 1U);
        const std::uint32_t b = kth(n_valid / 2U);
        mb = (a + b) / 2U; // int((a + b) / 2) for non-negative a, b
    }
    if (mb + 1U >= num_bins) {
        mb = (num_bins >= 2U) ? num_bins - 2U : 0U;
    }
    return static_cast<std::uint8_t>(mb);
}

/// The screen on the level's rows t in [0, n_root): leaf leaf_ids[t], gradient g[t], weight u[t]
/// (the hessian), row index rows[t] (or t when contiguous) into the column-major bins.
inline Seed screen(const Columns& cols, const std::uint8_t* bins, std::size_t n,
                   const std::uint32_t* rows, bool is_contiguous, std::size_t n_root,
                   const std::uint8_t* leaf_ids, std::size_t n_leaves, const float* g,
                   const float* u, const double* phi, const std::int32_t* leaf_c,
                   std::int32_t min_c) {
    Seed out;
    const std::size_t p = cols.feature.size();
    if (p < 2U) {
        return out;
    }
    const std::size_t n_pairs = p * (p - 1U) / 2U;
    out.bar = exp_brd::harmonic_H(static_cast<double>(n_pairs));
    const std::int32_t c_min = std::max<std::int32_t>(4 * min_c, 8);
    std::vector<std::vector<std::uint32_t>> lr(n_leaves);
    bool any = false;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        any = any || (leaf_c[l] >= c_min && phi[l] > 0.0);
    }
    if (!any) {
        return out;
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t l = leaf_ids[t];
        // A zero-weight row (H3's half B) is not seen by the search: not by the screen either.
        if (leaf_c[l] >= c_min && phi[l] > 0.0 && (g[t] != 0.0F || u[t] != 0.0F)) {
            lr[l].push_back(static_cast<std::uint32_t>(t));
        }
    }
    const std::size_t pp = p * p;
    std::vector<double> c_sum(pp, 0.0);
    std::vector<double> v_sum(pp, 0.0);
    std::vector<double> z2(pp, 0.0);
    std::vector<std::int32_t> s_cnt(pp, 0);
    std::vector<double> cl(pp);
    std::vector<double> vm(pp);
    std::vector<double> vs(pp);
    std::vector<double> mean(p);
    std::vector<double> mrow(p);
    // Speed (brd-speed, bit-identical): the leaf's median signs are read once per (column, row),
    // column by column (sequential in the column-major bins), into a row-major sign matrix; a
    // column's mean is its exact integer sign sum over the rows (as the +-1.0 sums before). The
    // contrasts keep their row order per pair, so every sum is the same as the per-row loop's.
    std::vector<std::int8_t> sg;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        const auto& rl = lr[l];
        if (rl.empty()) {
            continue;
        }
        const std::size_t m = rl.size();
        const auto nl = static_cast<double>(m);
        double gm = 0.0;
        for (const std::uint32_t t : rl) {
            gm += static_cast<double>(g[t]);
        }
        sg.resize(m * p);
        for (std::size_t j = 0; j < p; ++j) {
            const std::uint8_t* col = bins + static_cast<std::size_t>(cols.feature[j]) * n;
            const std::uint8_t med = cols.med[j];
            const std::uint8_t nanb = cols.nan_bin[j];
            std::int64_t ssum = 0;
            for (std::size_t r = 0; r < m; ++r) {
                const std::uint32_t t = rl[r];
                const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                const std::int8_t sv = (b > med && b != nanb) ? std::int8_t{1} : std::int8_t{-1};
                sg[r * p + j] = sv;
                ssum += sv;
            }
            mean[j] = static_cast<double>(ssum);
        }
        gm /= nl;
        for (std::size_t j = 0; j < p; ++j) {
            mean[j] /= nl;
        }
        std::fill(cl.begin(), cl.end(), 0.0);
        std::fill(vm.begin(), vm.end(), 0.0);
        std::fill(vs.begin(), vs.end(), 0.0);
        double* __restrict clp = cl.data();
        double* __restrict vmp = vm.data();
        double* __restrict vsp = vs.data();
        double* __restrict mr = mrow.data();
        for (std::size_t r = 0; r < m; ++r) {
            const std::uint32_t t = rl[r];
            const double gl = static_cast<double>(g[t]) - gm;
            const double ul = static_cast<double>(u[t]);
            const double gg = gl * gl;
            const std::int8_t* sr = sg.data() + r * p;
            for (std::size_t j = 0; j < p; ++j) {
                mr[j] = static_cast<double>(sr[j]) - mean[j];
            }
            for (std::size_t j = 0; j + 1U < p; ++j) {
                const double mj = mr[j];
                const double mj2 = mj * mj;
                const double gmj = gl * mj;
                double* __restrict cj = clp + j * p;
                double* __restrict vmj = vmp + j * p;
                double* __restrict vsj = vsp + j * p;
                for (std::size_t k = j + 1U; k < p; ++k) {
                    const double mk = mr[k];
                    const double m22 = mj2 * mk * mk;
                    cj[k] += gmj * mk;
                    vmj[k] += ul * m22;
                    vsj[k] += gg * m22;
                }
            }
        }
        for (std::size_t j = 0; j + 1U < p; ++j) {
            for (std::size_t k = j + 1U; k < p; ++k) {
                const std::size_t i = j * p + k;
                const double v = std::max(phi[l] * vm[i], vs[i]);
                if (v > 1e-18) {
                    c_sum[i] += cl[i];
                    v_sum[i] += v;
                    z2[i] += cl[i] * cl[i] / std::max(v, 1e-30);
                    ++s_cnt[i];
                }
            }
        }
    }
    // The two candidates: the largest pooled statistic and the largest standardized sum.
    std::size_t i_m = pp;
    std::size_t i_t = pp;
    double best_m = -1.0;
    double best_t = -1e9;
    for (std::size_t j = 0; j + 1U < p; ++j) {
        for (std::size_t k = j + 1U; k < p; ++k) {
            const std::size_t i = j * p + k;
            if (s_cnt[i] <= 0) {
                continue;
            }
            const double zm =
                (v_sum[i] > 1e-18) ? c_sum[i] * c_sum[i] / std::max(v_sum[i], 1e-30) : 0.0;
            const double sc = s_cnt[i];
            const double zt = (z2[i] - sc) / std::sqrt(std::max(2.0 * sc, 1.0));
            if (zm > best_m) {
                best_m = zm;
                i_m = i;
            }
            if (zt > best_t) {
                best_t = zt;
                i_t = i;
            }
        }
    }
    double best_u = -1.0;
    for (const std::size_t i : {std::min(i_m, i_t), std::max(i_m, i_t)}) {
        if (i >= pp) {
            continue;
        }
        const double s = s_cnt[i];
        const double lp_tot = exp_a1::log_chi2_sf(s, z2[i]);
        double u_p = 0.0;
        if (s_cnt[i] > 1) {
            const double zm =
                (v_sum[i] > 1e-18) ? c_sum[i] * c_sum[i] / std::max(v_sum[i], 1e-30) : 0.0;
            const double lp_m = exp_a1::log_chi2_sf(1.0, zm);
            u_p = -std::min(0.0, std::min(lp_m, lp_tot) + detm::log_det(2.0));
        } else {
            u_p = -lp_tot;
        }
        if (u_p > best_u) {
            best_u = u_p;
            const std::size_t j = i / p;
            out.feature = cols.feature[j];
            out.bin = cols.med[j];
        }
    }
    out.u = best_u;
    out.found = best_u > out.bar;
    return out;
}

} // namespace miter::exp_pair
