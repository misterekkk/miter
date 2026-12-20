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
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/det_math.hpp"
#include "core/exp_brd.hpp"
#include "core/exp_fast.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/leaf_id.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace miter::exp_pair {

struct Seed {
    bool found = false;
    std::uint32_t feature = 0U; // dataset feature index
    std::uint8_t bin = 0U;      // left iff bin <= this (median bin)
    // The winning pair's other column and its median bin (has2: a (num, num) pair won).
    bool has2 = false;
    std::uint32_t feature2 = 0U;
    std::uint8_t bin2 = 0U;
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

/// Algebraic s_j^2 = 1 minority-bit active-list screen (MITER_EXP_FAST=pairfast).
/// Mathematically identical to screen() to machine precision; zero multiplications in inner loop
/// and all terms of vm/vs are strictly non-negative because c_j = q_j <= 0.5.
inline Seed screen_fast(const Columns& cols, const std::uint8_t* bins, std::size_t n,
                        const std::uint32_t* rows, bool is_contiguous, std::size_t n_root,
                        const LeafId* leaf_ids, std::size_t n_leaves, const float* g,
                        const float* u, const double* phi, const std::int32_t* leaf_c,
                        std::int32_t min_c, int n_threads = 0) {
    const bool mt = n_threads > 0;
    const int nt = mt ? n_threads : 1;
    Seed out;
    const std::size_t p = cols.feature.size();
    if (p < 2U) {
        return out;
    }
    const std::size_t n_pairs = p * (p - 1U) / 2U;
    out.bar = exp_brd::harmonic_H(static_cast<double>(n_pairs));
    const std::int32_t c_min = std::max<std::int32_t>(4 * min_c, 8);
    bool any = false;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        any = any || (leaf_c[l] >= c_min && phi[l] > 0.0);
    }
    if (!any) {
        return out;
    }
    struct Scratch {
        std::vector<std::vector<std::uint32_t>> lr;
        std::vector<double> c_sum, v_sum, z2;
        std::vector<std::int32_t> s_cnt;
        std::vector<double> gr, ur, qr;
        std::vector<std::uint64_t> bits;
        std::vector<double> sigma, cj, alpha, beta, mg, mu, mq;
        std::vector<double> sg_tot, su_tot, sq_tot;
        std::vector<std::vector<double>> sg_thr, su_thr, sq_thr;
        std::vector<std::uint16_t> act_idx;
    };
    thread_local Scratch sc;
    sc.lr.resize(n_leaves);
    for (std::size_t l = 0; l < n_leaves; ++l) {
        sc.lr[l].clear();
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t l = leaf_ids[t];
        if (leaf_c[l] >= c_min && phi[l] > 0.0 && (g[t] != 0.0F || u[t] != 0.0F)) {
            sc.lr[l].push_back(static_cast<std::uint32_t>(t));
        }
    }
    const std::size_t pp = p * p;
    const std::size_t nw = (p + 63U) / 64U;
    sc.c_sum.assign(pp, 0.0);
    sc.v_sum.assign(pp, 0.0);
    sc.z2.assign(pp, 0.0);
    sc.s_cnt.assign(pp, 0);
    sc.sigma.resize(p);
    sc.cj.resize(p);
    sc.alpha.resize(p);
    sc.beta.resize(p);
    sc.mg.resize(p);
    sc.mu.resize(p);
    sc.mq.resize(p);
    sc.sg_tot.resize(pp);
    sc.su_tot.resize(pp);
    sc.sq_tot.resize(pp);
    sc.act_idx.resize(p);

    for (std::size_t l = 0; l < n_leaves; ++l) {
        const auto& rl = sc.lr[l];
        if (rl.empty()) {
            continue;
        }
        const std::size_t m = rl.size();
        const double nl = static_cast<double>(m);
        double gm = 0.0;
        for (const std::uint32_t t : rl) {
            gm += static_cast<double>(g[t]);
        }
        gm /= nl;
        sc.gr.resize(m);
        sc.ur.resize(m);
        sc.qr.resize(m);
        double tg = 0.0;
        double tu = 0.0;
        double tq = 0.0;
        for (std::size_t r = 0; r < m; ++r) {
            const std::uint32_t t = rl[r];
            const double gl = static_cast<double>(g[t]) - gm;
            const double ul = static_cast<double>(u[t]);
            const double ql = gl * gl;
            sc.gr[r] = gl;
            sc.ur[r] = ul;
            sc.qr[r] = ql;
            tg += gl;
            tu += ul;
            tq += ql;
        }
        // Build row-major packed bitset of minority side x_{r,j} in {0, 1}.
        sc.bits.assign(m * nw, 0ULL);
        sc.mg.assign(p, 0.0);
        sc.mu.assign(p, 0.0);
        sc.mq.assign(p, 0.0);
        const double* grp = sc.gr.data();
        const double* urp = sc.ur.data();
        const double* qrp = sc.qr.data();
        const std::uint32_t* rl_p = rl.data();
        std::uint64_t* bits_p = sc.bits.data();
        double* sigma_p = sc.sigma.data();
        double* cj_p = sc.cj.data();
        double* alpha_p = sc.alpha.data();
        double* beta_p = sc.beta.data();
        double* mg_p = sc.mg.data();
        double* mu_p = sc.mu.data();
        double* mq_p = sc.mq.data();
        const bool par_col = mt && p >= 32U && m >= 256U;
#pragma omp parallel for schedule(static) num_threads(nt) if (par_col)
        for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(p); ++js) {
            const auto j = static_cast<std::size_t>(js);
            const std::uint8_t* col = bins + static_cast<std::size_t>(cols.feature[j]) * n;
            const std::uint8_t med = cols.med[j];
            const std::uint8_t nanb = cols.nan_bin[j];
            std::size_t npos = 0U;
            for (std::size_t r = 0; r < m; ++r) {
                const std::uint32_t t = rl_p[r];
                const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                npos += (b > med && b != nanb) ? 1U : 0U;
            }
            const bool flip = npos > (m - npos);
            const std::size_t qcnt = flip ? (m - npos) : npos;
            const double qj = static_cast<double>(qcnt) / nl;
            sigma_p[j] = flip ? -1.0 : 1.0;
            cj_p[j] = qj;
            alpha_p[j] = 1.0 - 2.0 * qj;
            beta_p[j] = qj * qj;
            const std::size_t w = j >> 6U;
            const std::uint64_t mask = std::uint64_t{1} << (j & 63U);
            double mjg = 0.0;
            double mju = 0.0;
            double mjq = 0.0;
            for (std::size_t r = 0; r < m; ++r) {
                const std::uint32_t t = rl_p[r];
                const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                const bool pos = (b > med && b != nanb);
                if (pos != flip) {
                    if (!par_col) {
                        bits_p[r * nw + w] |= mask;
                    }
                    mjg += grp[r];
                    mju += urp[r];
                    mjq += qrp[r];
                }
            }
            mg_p[j] = mjg;
            mu_p[j] = mju;
            mq_p[j] = mjq;
        }
        if (par_col) {
            // Race-free bit packing by word w (each thread owns word w across all rows).
#pragma omp parallel for schedule(static) num_threads(nt)
            for (std::ptrdiff_t ws = 0; ws < static_cast<std::ptrdiff_t>(nw); ++ws) {
                const auto w = static_cast<std::size_t>(ws);
                const std::size_t j0 = w * 64U;
                const std::size_t j1 = std::min(p, j0 + 64U);
                for (std::size_t j = j0; j < j1; ++j) {
                    const std::uint8_t* col = bins + static_cast<std::size_t>(cols.feature[j]) * n;
                    const std::uint8_t med = cols.med[j];
                    const std::uint8_t nanb = cols.nan_bin[j];
                    const bool flip = (sigma_p[j] < 0.0);
                    const std::uint64_t mask = std::uint64_t{1} << (j - j0);
                    for (std::size_t r = 0; r < m; ++r) {
                        const std::uint32_t t = rl_p[r];
                        const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                        if ((b > med && b != nanb) != flip) {
                            bits_p[r * nw + w] |= mask;
                        }
                    }
                }
            }
        }
        const int use_nt = (mt && m >= 512U && p >= 16U) ? nt : 1;
        const std::uint64_t* bp = bits_p;
        const auto accum_range = [bp, nw, pp, p, grp, urp, qrp](std::size_t r0, std::size_t r1,
                                                               double* sg, double* su, double* sq,
                                                               std::uint16_t* act) {
            std::fill_n(sg, pp, 0.0);
            std::fill_n(su, pp, 0.0);
            std::fill_n(sq, pp, 0.0);
            for (std::size_t r = r0; r < r1; ++r) {
                const std::uint64_t* rb = bp + r * nw;
                std::size_t k_act = 0U;
                for (std::size_t w = 0; w < nw; ++w) {
                    std::uint64_t word = rb[w];
                    const std::uint16_t base = static_cast<std::uint16_t>(w * 64U);
                    while (word != 0ULL) {
                        const unsigned tz = static_cast<unsigned>(std::countr_zero(word));
                        act[k_act++] = static_cast<std::uint16_t>(base + tz);
                        word &= (word - 1ULL);
                    }
                }
                if (k_act < 2U) {
                    continue;
                }
                const double grv = grp[r];
                const double urv = urp[r];
                const double qrv = qrp[r];
                for (std::size_t a = 0; a + 1U < k_act; ++a) {
                    const std::size_t row_off = static_cast<std::size_t>(act[a]) * p;
                    double* __restrict sg_r = sg + row_off;
                    double* __restrict su_r = su + row_off;
                    double* __restrict sq_r = sq + row_off;
                    for (std::size_t b = a + 1U; b < k_act; ++b) {
                        const std::size_t jb = act[b];
                        sg_r[jb] += grv;
                        su_r[jb] += urv;
                        sq_r[jb] += qrv;
                    }
                }
            }
        };
        if (use_nt <= 1) {
            accum_range(0U, m, sc.sg_tot.data(), sc.su_tot.data(), sc.sq_tot.data(),
                        sc.act_idx.data());
        } else {
            sc.sg_thr.resize(static_cast<std::size_t>(use_nt));
            sc.su_thr.resize(static_cast<std::size_t>(use_nt));
            sc.sq_thr.resize(static_cast<std::size_t>(use_nt));
            std::vector<double*> sgp(use_nt), sup(use_nt), sqp(use_nt);
            for (int ti = 0; ti < use_nt; ++ti) {
                sc.sg_thr[ti].resize(pp);
                sc.su_thr[ti].resize(pp);
                sc.sq_thr[ti].resize(pp);
                sgp[ti] = sc.sg_thr[ti].data();
                sup[ti] = sc.su_thr[ti].data();
                sqp[ti] = sc.sq_thr[ti].data();
            }
            double** sgpp = sgp.data();
            double** supp = sup.data();
            double** sqpp = sqp.data();
#pragma omp parallel num_threads(use_nt)
            {
#ifdef _OPENMP
                const int ti = omp_get_thread_num();
#else
                const int ti = 0;
#endif
                const std::size_t r0 = (m * static_cast<std::size_t>(ti)) /
                                       static_cast<std::size_t>(use_nt);
                const std::size_t r1 = (m * static_cast<std::size_t>(ti + 1)) /
                                       static_cast<std::size_t>(use_nt);
                std::vector<std::uint16_t> act_loc(p);
                accum_range(r0, r1, sgpp[ti], supp[ti], sqpp[ti], act_loc.data());
            }
            std::fill(sc.sg_tot.begin(), sc.sg_tot.end(), 0.0);
            std::fill(sc.su_tot.begin(), sc.su_tot.end(), 0.0);
            std::fill(sc.sq_tot.begin(), sc.sq_tot.end(), 0.0);
            for (int ti = 0; ti < use_nt; ++ti) {
                const double* sgt = sc.sg_thr[ti].data();
                const double* sut = sc.su_thr[ti].data();
                const double* sqt = sc.sq_thr[ti].data();
                for (std::size_t i = 0; i < pp; ++i) {
                    sc.sg_tot[i] += sgt[i];
                    sc.su_tot[i] += sut[i];
                    sc.sq_tot[i] += sqt[i];
                }
            }
        }
        const double phi_l = phi[l];
        for (std::size_t j = 0; j + 1U < p; ++j) {
            const double sig_j = sc.sigma[j];
            const double cj_ = sc.cj[j];
            const double aj = sc.alpha[j];
            const double bj = sc.beta[j];
            const double mgj = sc.mg[j];
            const double muj = sc.mu[j];
            const double mqj = sc.mq[j];
            for (std::size_t k = j + 1U; k < p; ++k) {
                const std::size_t i = j * p + k;
                const double ck_ = sc.cj[k];
                const double ak = sc.alpha[k];
                const double bk = sc.beta[k];
                const double clv = 4.0 * sig_j * sc.sigma[k] *
                                   (sc.sg_tot[i] - ck_ * mgj - cj_ * sc.mg[k] + cj_ * ck_ * tg);
                const double vmv = 16.0 * (aj * ak * sc.su_tot[i] + aj * bk * muj +
                                           bj * ak * sc.mu[k] + bj * bk * tu);
                const double vsv = 16.0 * (aj * ak * sc.sq_tot[i] + aj * bk * mqj +
                                           bj * ak * sc.mq[k] + bj * bk * tq);
                const double v = std::max(phi_l * vmv, vsv);
                if (v > 1e-18) {
                    sc.c_sum[i] += clv;
                    sc.v_sum[i] += v;
                    sc.z2[i] += clv * clv / std::max(v, 1e-30);
                    ++sc.s_cnt[i];
                }
            }
        }
    }
    std::size_t i_m = pp;
    std::size_t i_t = pp;
    double best_m = -1.0;
    double best_t = -1e9;
    for (std::size_t j = 0; j + 1U < p; ++j) {
        for (std::size_t k = j + 1U; k < p; ++k) {
            const std::size_t i = j * p + k;
            if (sc.s_cnt[i] <= 0) {
                continue;
            }
            const double zm =
                (sc.v_sum[i] > 1e-18) ? sc.c_sum[i] * sc.c_sum[i] / std::max(sc.v_sum[i], 1e-30) : 0.0;
            const double s = sc.s_cnt[i];
            const double zt = (sc.z2[i] - s) / std::sqrt(std::max(2.0 * s, 1.0));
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
        const double s = sc.s_cnt[i];
        const double lp_tot = exp_a1::log_chi2_sf(s, sc.z2[i]);
        double u_p = 0.0;
        if (sc.s_cnt[i] > 1) {
            const double zm =
                (sc.v_sum[i] > 1e-18) ? sc.c_sum[i] * sc.c_sum[i] / std::max(sc.v_sum[i], 1e-30) : 0.0;
            const double lp_m = exp_a1::log_chi2_sf(1.0, zm);
            u_p = -std::min(0.0, std::min(lp_m, lp_tot) + detm::log_det(2.0));
        } else {
            u_p = -lp_tot;
        }
        if (u_p > best_u) {
            best_u = u_p;
            const std::size_t j = i / p;
            const std::size_t k = i % p;
            out.feature = cols.feature[j];
            out.bin = cols.med[j];
            out.has2 = true;
            out.feature2 = cols.feature[k];
            out.bin2 = cols.med[k];
        }
    }
    out.u = best_u;
    out.found = best_u > out.bar;
    return out;
}

/// The screen on the level's rows t in [0, n_root): leaf leaf_ids[t], gradient g[t], weight u[t]
/// (the hessian), row index rows[t] (or t when contiguous) into the column-major bins.
inline Seed screen(const Columns& cols, const std::uint8_t* bins, std::size_t n,
                   const std::uint32_t* rows, bool is_contiguous, std::size_t n_root,
                   const LeafId* leaf_ids, std::size_t n_leaves, const float* g, const float* u,
                   const double* phi, const std::int32_t* leaf_c, std::int32_t min_c,
                   int n_threads = 0) {
    if (exp_fast::cfg().pairfast) {
        return screen_fast(cols, bins, n, rows, is_contiguous, n_root, leaf_ids, n_leaves, g, u,
                           phi, leaf_c, min_c, n_threads);
    }
    // n_threads > 0 (MITER_EXP_BRD=pairmt): the loops over columns and pairs run on n_threads
    // threads, each pair's sums still in row order (the same bits as n_threads = 0, the
    // sequential path).
    const bool mt = n_threads > 0;
    const int nt = mt ? n_threads : 1;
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
    std::vector<double> mc; // pairmt: centred signs, row-major
    std::vector<double> rg; // pairmt: per row g~, u, g~^2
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
#pragma omp parallel for schedule(static) num_threads(nt) if (mt && p >= 64U)
        for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(p); ++js) {
            const auto j = static_cast<std::size_t>(js);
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
        if (mt) {
            // Every (row, column) centred sign once, then the pairs by first column j over the
            // threads (row j of cl / vm / vs is written by one thread only), rows in order inside.
            mc.resize(m * p);
            rg.resize(3U * m);
            for (std::size_t r = 0; r < m; ++r) {
                const std::uint32_t t = rl[r];
                const double gl = static_cast<double>(g[t]) - gm;
                rg[3U * r] = gl;
                rg[3U * r + 1U] = static_cast<double>(u[t]);
                rg[3U * r + 2U] = gl * gl;
                const std::int8_t* sr = sg.data() + r * p;
                double* mcr = mc.data() + r * p;
                for (std::size_t j = 0; j < p; ++j) {
                    mcr[j] = static_cast<double>(sr[j]) - mean[j];
                }
            }
            const double* mcp = mc.data();
            const double* rgp = rg.data();
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
            for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(p - 1U); ++js) { // p >= 2 here
                const auto j = static_cast<std::size_t>(js);
                double* __restrict cj = clp + j * p;
                double* __restrict vmj = vmp + j * p;
                double* __restrict vsj = vsp + j * p;
                for (std::size_t r = 0; r < m; ++r) {
                    const double gl = rgp[3U * r];
                    const double ul = rgp[3U * r + 1U];
                    const double gg = rgp[3U * r + 2U];
                    const double* __restrict mrr = mcp + r * p;
                    const double mj = mrr[j];
                    const double mj2 = mj * mj;
                    const double gmj = gl * mj;
                    for (std::size_t k = j + 1U; k < p; ++k) {
                        const double mk = mrr[k];
                        const double m22 = mj2 * mk * mk;
                        cj[k] += gmj * mk;
                        vmj[k] += ul * m22;
                        vsj[k] += gg * m22;
                    }
                }
            }
        }
        for (std::size_t r = 0; r < m && !mt; ++r) {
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
#pragma omp parallel for schedule(static) num_threads(nt) if (mt && p >= 64U)
        for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(p - 1U); ++js) { // p >= 2 here
            const auto j = static_cast<std::size_t>(js);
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
            const std::size_t k = i % p;
            out.feature = cols.feature[j];
            out.bin = cols.med[j];
            out.has2 = true;
            out.feature2 = cols.feature[k];
            out.bin2 = cols.med[k];
        }
    }
    out.u = best_u;
    out.found = best_u > out.bar;
    return out;
}

/// MITER_EXP_BRD=pairall: the work budget of one screen, in (row, pair) cells of its inner loop
/// (PERF only: it decides how many columns are screened, never the bar).
inline constexpr double kPairWork = 33554432.0; // 2^25
/// pairall never screens fewer columns than the old first-64 cap did.
inline constexpr std::size_t kPairMinCols = 64U;

/// MITER_EXP_BRD=pairall: the columns of the screen. Every column when the level's eligible rows
/// times the pairs fit kPairWork; else the M columns (M = the most that fit, at least
/// kPairMinCols) whose leaf-pooled main effect has the smallest p-value: per column, over the
/// screen's leaves, C_l = sum g~ m~ and V_l = max(phi_l sum u m~^2, sum g~^2 m~^2) (the pair
/// statistic's sandwich with one sign column), p = P(chi2_s > sum C_l^2 / V_l). Under the null of
/// no signal a column's main-effect contrast and its pairs' interaction contrasts are uncorrelated
/// (centred signs), so ranking by it is an independent filter (Bourgon, Gentleman & Huber 2010,
/// PNAS 107:9546): the bar H(pairs screened) of `screen` keeps its level. Effect heredity
/// (interactions mostly involve columns with a main effect) is why it keeps power; the old cap
/// took the first 64 columns in column order instead. Ties keep the lower column; the selected
/// columns stay in column order. Thread-count independent (one thread, row order).
inline Columns select_columns(const Columns& cols, const std::uint8_t* bins, std::size_t n,
                              const std::uint32_t* rows, bool is_contiguous, std::size_t n_root,
                              const LeafId* leaf_ids, std::size_t n_leaves, const float* g,
                              const float* u, const double* phi, const std::int32_t* leaf_c,
                              std::int32_t min_c, std::size_t* n_pairs_all = nullptr,
                              int n_threads = 0) {
    const std::size_t p = cols.feature.size();
    if (n_pairs_all != nullptr) {
        *n_pairs_all = (p >= 2U) ? p * (p - 1U) / 2U : 0U;
    }
    const std::int32_t c_min = std::max<std::int32_t>(4 * min_c, 8);
    std::vector<std::vector<std::uint32_t>> lr(n_leaves);
    std::size_t n_used = 0U;
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t l = leaf_ids[t];
        if (leaf_c[l] >= c_min && phi[l] > 0.0 && (g[t] != 0.0F || u[t] != 0.0F)) {
            lr[l].push_back(static_cast<std::uint32_t>(t));
            ++n_used;
        }
    }
    const double rows_d = static_cast<double>(std::max<std::size_t>(n_used, 1U));
    // The most columns M with rows * M (M - 1) / 2 <= kPairWork.
    const double m_fit = 0.5 + std::sqrt(0.25 + 2.0 * kPairWork / rows_d);
    const std::size_t m_max = std::max(kPairMinCols, static_cast<std::size_t>(m_fit));
    if (p <= m_max || n_used == 0U) {
        return cols;
    }
    std::vector<double> lp_col(p, 0.0);
    std::vector<double> zsum(p, 0.0);
    std::vector<std::int32_t> scnt(p, 0);
    // One column's main-effect contrast in leaf l (gm: the leaf's mean gradient); the sums over
    // the leaves go into zsum[j] / scnt[j] in leaf order.
    const bool one_pass = exp_fast::cfg().pairfast2;
    std::vector<double> gms(n_leaves, 0.0);
    std::vector<double> tus(one_pass ? n_leaves : 0U, 0.0);
    std::vector<double> tqs(one_pass ? n_leaves : 0U, 0.0);
    for (std::size_t l = 0; l < n_leaves; ++l) {
        const auto& rl = lr[l];
        if (rl.empty()) {
            continue;
        }
        const auto nl = static_cast<double>(rl.size());
        double gm = 0.0;
        for (const std::uint32_t t : rl) {
            gm += static_cast<double>(g[t]);
        }
        gm /= nl;
        gms[l] = gm;
        if (one_pass) {
            double tu = 0.0;
            double tq = 0.0;
            for (const std::uint32_t t : rl) {
                const double gl = static_cast<double>(g[t]) - gm;
                tu += static_cast<double>(u[t]);
                tq += gl * gl;
            }
            tus[l] = tu;
            tqs[l] = tq;
        }
    }
    const auto col_leaf = [&](std::size_t l, std::size_t j, double gm) {
        const auto& rl = lr[l];
        const auto nl = static_cast<double>(rl.size());
        const std::uint8_t* col = bins + static_cast<std::size_t>(cols.feature[j]) * n;
        const std::uint8_t med = cols.med[j];
        const std::uint8_t nanb = cols.nan_bin[j];
        if (one_pass) {
            // Exact algebraic 1-pass contrast (m = 2*(x - q), sum g~ = 0):
            //   c  = 2 * mg_pos
            //   vm = 4 * ((1 - 2q) * mu_pos + q^2 * tu_l)
            //   vs = 4 * ((1 - 2q) * mq_pos + q^2 * tq_l)
            std::size_t npos = 0U;
            double mg_pos = 0.0;
            double mu_pos = 0.0;
            double mq_pos = 0.0;
            for (const std::uint32_t t : rl) {
                const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                if (b > med && b != nanb) {
                    const double gl = static_cast<double>(g[t]) - gm;
                    ++npos;
                    mg_pos += gl;
                    mu_pos += static_cast<double>(u[t]);
                    mq_pos += gl * gl;
                }
            }
            const double q = static_cast<double>(npos) / nl;
            const double alpha = 1.0 - 2.0 * q;
            const double beta = q * q;
            const double c = 2.0 * mg_pos;
            const double vm = 4.0 * (alpha * mu_pos + beta * tus[l]);
            const double vs = 4.0 * (alpha * mq_pos + beta * tqs[l]);
            const double v = std::max(phi[l] * vm, vs);
            if (v > 1e-18) {
                zsum[j] += c * c / std::max(v, 1e-30);
                ++scnt[j];
            }
            return;
        }
        {
            std::int64_t ssum = 0;
            for (const std::uint32_t t : rl) {
                const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                ssum += (b > med && b != nanb) ? 1 : -1;
            }
            const double mean = static_cast<double>(ssum) / nl;
            double c = 0.0;
            double vm = 0.0;
            double vs = 0.0;
            for (const std::uint32_t t : rl) {
                const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                const double m = ((b > med && b != nanb) ? 1.0 : -1.0) - mean;
                const double gl = static_cast<double>(g[t]) - gm;
                c += gl * m;
                vm += static_cast<double>(u[t]) * m * m;
                vs += gl * gl * m * m;
            }
            const double v = std::max(phi[l] * vm, vs);
            if (v > 1e-18) {
                zsum[j] += c * c / std::max(v, 1e-30);
                ++scnt[j];
            }
        }
    };
    if (n_threads > 0) {
        // MITER_EXP_BRD=pairmt: the columns over the threads, each column's leaves in order.
#pragma omp parallel for schedule(dynamic, 8) num_threads(n_threads)
        for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(p); ++js) {
            const auto j = static_cast<std::size_t>(js);
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (!lr[l].empty()) {
                    col_leaf(l, j, gms[l]);
                }
            }
        }
    } else {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (lr[l].empty()) {
                continue;
            }
            for (std::size_t j = 0; j < p; ++j) {
                col_leaf(l, j, gms[l]);
            }
        }
    }
    for (std::size_t j = 0; j < p; ++j) {
        lp_col[j] =
            (scnt[j] > 0) ? exp_a1::log_chi2_sf(static_cast<double>(scnt[j]), zsum[j]) : 0.0;
    }
    std::vector<std::uint32_t> order(p);
    for (std::size_t j = 0; j < p; ++j) {
        order[j] = static_cast<std::uint32_t>(j);
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return lp_col[a] < lp_col[b]; });
    order.resize(m_max);
    std::sort(order.begin(), order.end());
    Columns out;
    out.key = cols.key;
    out.key_n = cols.key_n;
    for (const std::uint32_t j : order) {
        out.feature.push_back(cols.feature[j]);
        out.med.push_back(cols.med[j]);
        out.nan_bin.push_back(cols.nan_bin[j]);
    }
    return out;
}

} // namespace miter::exp_pair
