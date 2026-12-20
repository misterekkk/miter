#pragma once

// MITER_EXP_BRD=paircat (research switch, off by default; needs pair; notes/miter_v2/PORT_CAT.md):
// the (num, cat) and (cat, cat) parts of the prototype's within-leaf 2-way interaction screen
// (notes/gemini_brd_v2/sim_brd_v2.py walsh_pair_screen; the (num, num) part is exp_pair.hpp).
// Same leaves (>= max(4 min_c, 8) rows, phi_l > 0), same centred gradients g~ and centred median
// signs m~, same sandwich floor V = max(phi_l sum u (.)^2, sum g~^2 (.)^2), one -ln p currency:
// - (num j, cat c): per leaf the ANOVA of the contrasts S_cb = sum_{rows of category b} m~_j g~
//   over the active categories (V_cb > 1e-18): q_l = sum S^2 / V - (sum S)^2 / sum V on
//   df_l = active - 1; Q_tot, df_tot sum the leaves with df_l >= 1; the pooled Q_m, df_m from the
//   leaves' summed S and V. Candidates: the column of the largest standardized pooled and of the
//   largest standardized total statistic. A winner seeds its numeric column at the median bin.
// - (cat a, cat b) (both <= 16 categories): per leaf the two-way additive-model residual
//   G - V (row mean + column mean - grand mean) of the cells' g~ sums, q_l = sum res^2 / V on
//   cells - rows - cols + 1 df (leaves with >= 4 active cells); pooled the same on the leaves'
//   sums. A winner seeds a categorical split of a: the categories whose entry of the leading left
//   singular vector of the pooled standardized residuals is <= its median (5 power steps).
// U = the smaller p-value of the two statistics times 2 (or the one defined); the screen's bar is
// H(number of pairs of all three kinds), so with paircat the (num, num) part shares it.
// Columns: categorical columns with 3..32 categories (the first 16), (cat, cat) those with <= 16
// (the first 12). All sums run in row order within a leaf, leaves in order: thread-count and
// platform independent (sqrt is the only math function).

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/exp_fast.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/exp_pair.hpp"
#include "core/leaf_id.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace miter::exp_paircat {

inline constexpr double kLn2 = 0.69314718055994530942;

struct CatCols {
    std::vector<std::uint32_t> feature; // dataset feature index
    std::vector<std::uint32_t> nb;      // bins of the column (code range)
    std::vector<std::uint32_t> n_cats;  // categories holding training rows (the type test)
};

struct Result {
    double u = -1.0; // best U over the (num, cat) and (cat, cat) pairs (-1: none)
    bool is_cat = false;
    std::uint32_t feature = 0U;     // numeric seed: column + median bin; categorical: column
    std::uint8_t bin = 0U;          // numeric seed's median bin
    std::vector<std::uint8_t> mask; // categorical seed: 1 = the bin goes left
    std::size_t n_pairs = 0U;       // (num, cat) + (cat, cat) pairs screened
};

inline double u_of(double df_m, double q_m, double df_t, double q_t) {
    if (df_t > df_m && df_m >= 1.0) {
        return -std::min(
            0.0, std::min(exp_a1::log_chi2_sf(df_m, q_m), exp_a1::log_chi2_sf(df_t, q_t)) + kLn2);
    }
    if (df_m >= 1.0) {
        return -exp_a1::log_chi2_sf(df_m, q_m);
    }
    return -exp_a1::log_chi2_sf(df_t, q_t);
}

/// Median as numpy (the mean of the two middle values for an even count).
inline double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size();
    return ((m % 2U) == 1U) ? v[m / 2U] : 0.5 * (v[m / 2U - 1U] + v[m / 2U]);
}

/// Fast row-packed, scratch-reusing, OpenMP-parallel, minority-bit active-list paircat screen.
inline Result screen_fast(const exp_pair::Columns& num, const CatCols& cats,
                          const std::uint8_t* bins, std::size_t n, const std::uint32_t* rows,
                          bool is_contiguous, std::size_t n_root, const LeafId* leaf_ids,
                          std::size_t n_leaves, const float* g, const float* u, const double* phi,
                          const std::int32_t* leaf_c, std::int32_t min_c, double best_u,
                          int n_threads = 0) {
    Result out;
    const std::size_t p = num.feature.size();
    std::vector<std::size_t> cc;
    std::vector<std::size_t> cs;
    for (std::size_t k = 0; k < cats.feature.size(); ++k) {
        if (cats.n_cats[k] >= 3U && cats.n_cats[k] <= 32U && cc.size() < 16U) {
            cc.push_back(k);
        }
    }
    for (const std::size_t k : cc) {
        if (cats.n_cats[k] <= 16U && cs.size() < 12U) {
            cs.push_back(k);
        }
    }
    const std::size_t n_nc = p * cc.size();
    const std::size_t n_cc = (cs.size() >= 2U) ? cs.size() * (cs.size() - 1U) / 2U : 0U;
    out.n_pairs = n_nc + n_cc;
    if (out.n_pairs == 0U) {
        return out;
    }
    const std::int32_t c_min = std::max<std::int32_t>(4 * min_c, 8);
    bool any = false;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        any = any || (leaf_c[l] >= c_min && phi[l] > 0.0);
    }
    if (!any) {
        return out;
    }
    struct LeafData {
        std::vector<std::uint32_t> rl;
        std::vector<double> gr, ur, qr;
        std::vector<std::uint64_t> num_bits; // m * nw
        std::vector<double> sigma, cj, alpha, beta;
        std::vector<std::uint8_t> cat_mat; // m * cc.size()
    };
    thread_local std::vector<LeafData> ldata;
    ldata.resize(n_leaves);
    for (std::size_t l = 0; l < n_leaves; ++l) {
        ldata[l].rl.clear();
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t l = leaf_ids[t];
        if (leaf_c[l] >= c_min && phi[l] > 0.0 && (g[t] != 0.0F || u[t] != 0.0F)) {
            ldata[l].rl.push_back(static_cast<std::uint32_t>(t));
        }
    }
    const auto code = [&](std::uint32_t f, std::uint32_t t) {
        return bins[static_cast<std::size_t>(f) * n + (is_contiguous ? t : rows[t])];
    };
    const std::size_t nw = (p + 63U) / 64U;
    const std::size_t n_cc_cols = cc.size();
    for (std::size_t l = 0; l < n_leaves; ++l) {
        auto& ld = ldata[l];
        const std::size_t m = ld.rl.size();
        if (m == 0U) {
            continue;
        }
        double gm = 0.0;
        for (const std::uint32_t t : ld.rl) {
            gm += static_cast<double>(g[t]);
        }
        gm /= static_cast<double>(m);
        ld.gr.resize(m);
        ld.ur.resize(m);
        ld.qr.resize(m);
        for (std::size_t r = 0; r < m; ++r) {
            const std::uint32_t t = ld.rl[r];
            const double gv = static_cast<double>(g[t]) - gm;
            ld.gr[r] = gv;
            ld.ur[r] = static_cast<double>(u[t]);
            ld.qr[r] = gv * gv;
        }
        // Pack categorical columns once per leaf into contiguous row-major uint8 matrix.
        ld.cat_mat.resize(m * n_cc_cols);
        for (std::size_t ci = 0; ci < n_cc_cols; ++ci) {
            const std::uint32_t fc = cats.feature[cc[ci]];
            const std::uint8_t* col = bins + static_cast<std::size_t>(fc) * n;
            for (std::size_t r = 0; r < m; ++r) {
                const std::uint32_t t = ld.rl[r];
                ld.cat_mat[r * n_cc_cols + ci] = col[is_contiguous ? t : rows[t]];
            }
        }
        if (n_nc > 0U) {
            ld.num_bits.assign(m * nw, 0ULL);
            ld.sigma.resize(p);
            ld.cj.resize(p);
            ld.alpha.resize(p);
            ld.beta.resize(p);
            for (std::size_t j = 0; j < p; ++j) {
                const std::uint32_t fn = num.feature[j];
                const std::uint8_t* col = bins + static_cast<std::size_t>(fn) * n;
                const std::uint8_t med = num.med[j];
                const std::uint8_t nanb = num.nan_bin[j];
                std::size_t npos = 0U;
                for (std::size_t r = 0; r < m; ++r) {
                    const std::uint32_t t = ld.rl[r];
                    const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                    npos += (b > med && b != nanb) ? 1U : 0U;
                }
                const bool flip = npos > (m - npos);
                const std::size_t qcnt = flip ? (m - npos) : npos;
                const double qj = static_cast<double>(qcnt) / static_cast<double>(m);
                ld.sigma[j] = flip ? -1.0 : 1.0;
                ld.cj[j] = qj;
                ld.alpha[j] = 1.0 - 2.0 * qj;
                ld.beta[j] = qj * qj;
                const std::size_t w = j >> 6U;
                const std::uint64_t mask = std::uint64_t{1} << (j & 63U);
                for (std::size_t r = 0; r < m; ++r) {
                    const std::uint32_t t = ld.rl[r];
                    const std::uint8_t b = col[is_contiguous ? t : rows[t]];
                    if ((b > med && b != nanb) != flip) {
                        ld.num_bits[r * nw + w] |= mask;
                    }
                }
            }
        }
    }
    const bool mt = n_threads > 0;
    const int nt = mt ? n_threads : 1;
    double bu = best_u;

    const LeafData* ldata_p = ldata.data();
    // (num, cat): parallelize across categorical columns cc[ci], reduce in deterministic order.
    if (p > 0U && !cc.empty()) {
        struct NcCand {
            bool valid = false;
            double up = -1.0;
            std::uint32_t feature = 0U;
            std::uint8_t bin = 0U;
        };
        std::vector<NcCand> nc_res(cc.size() * 2U);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (mt && cc.size() >= 2U)
        for (std::ptrdiff_t cis = 0; cis < static_cast<std::ptrdiff_t>(cc.size()); ++cis) {
            const auto ci = static_cast<std::size_t>(cis);
            const std::size_t k = cc[ci];
            const std::size_t nbc = cats.nb[k];
            thread_local std::vector<double> s_sum, v_sum, q_tot, df_tot, q_m, df_m;
            thread_local std::vector<double> mg, mu, mq, tg, tu, tq;
            s_sum.assign(nbc * p, 0.0);
            v_sum.assign(nbc * p, 0.0);
            q_tot.assign(p, 0.0);
            df_tot.assign(p, 0.0);
            mg.resize(nbc * p);
            mu.resize(nbc * p);
            mq.resize(nbc * p);
            tg.resize(nbc);
            tu.resize(nbc);
            tq.resize(nbc);
            for (std::size_t l = 0; l < n_leaves; ++l) {
                const auto& ld = ldata_p[l];
                const std::size_t m = ld.rl.size();
                if (m == 0U) {
                    continue;
                }
                std::fill(mg.begin(), mg.end(), 0.0);
                std::fill(mu.begin(), mu.end(), 0.0);
                std::fill(mq.begin(), mq.end(), 0.0);
                std::fill(tg.begin(), tg.end(), 0.0);
                std::fill(tu.begin(), tu.end(), 0.0);
                std::fill(tq.begin(), tq.end(), 0.0);
                for (std::size_t r = 0; r < m; ++r) {
                    const std::size_t b = ld.cat_mat[r * n_cc_cols + ci];
                    const double gv = ld.gr[r];
                    const double uv = ld.ur[r];
                    const double qv = ld.qr[r];
                    tg[b] += gv;
                    tu[b] += uv;
                    tq[b] += qv;
                    double* mgp = mg.data() + b * p;
                    double* mup = mu.data() + b * p;
                    double* mqp = mq.data() + b * p;
                    const std::uint64_t* rb = ld.num_bits.data() + r * nw;
                    for (std::size_t w = 0; w < nw; ++w) {
                        std::uint64_t word = rb[w];
                        const std::size_t base = w * 64U;
                        while (word != 0ULL) {
                            const std::size_t j = base + static_cast<std::size_t>(std::countr_zero(word));
                            mgp[j] += gv;
                            mup[j] += uv;
                            mqp[j] += qv;
                            word &= (word - 1ULL);
                        }
                    }
                }
                const double phi_l = phi[l];
                for (std::size_t j = 0; j < p; ++j) {
                    const double sig = ld.sigma[j];
                    const double cj_ = ld.cj[j];
                    const double aj = ld.alpha[j];
                    const double bj = ld.beta[j];
                    double s_col = 0.0;
                    double v_col = 0.0;
                    double q = 0.0;
                    int na = 0;
                    for (std::size_t b = 0; b < nbc; ++b) {
                        const std::size_t i = b * p + j;
                        const double slv = 2.0 * sig * (mg[i] - cj_ * tg[b]);
                        const double vmv = 4.0 * (aj * mu[i] + bj * tu[b]);
                        const double vsv = 4.0 * (aj * mq[i] + bj * tq[b]);
                        const double v = std::max(phi_l * vmv, vsv);
                        if (v > 1e-18) {
                            ++na;
                            s_col += slv;
                            v_col += v;
                            q += slv * slv / std::max(v, 1e-30);
                            s_sum[i] += slv;
                            v_sum[i] += v;
                        }
                    }
                    q -= s_col * s_col / std::max(v_col, 1e-30);
                    if (na - 1 >= 1) {
                        q_tot[j] += std::max(q, 0.0);
                        df_tot[j] += static_cast<double>(na - 1);
                    }
                }
            }
            q_m.assign(p, 0.0);
            df_m.assign(p, 0.0);
            std::size_t i_m = 0U;
            std::size_t i_t = 0U;
            double best_zm = -std::numeric_limits<double>::infinity();
            double best_zt = -std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < p; ++j) {
                double s = 0.0;
                double v = 0.0;
                double q = 0.0;
                int na = 0;
                for (std::size_t b = 0; b < nbc; ++b) {
                    const std::size_t i = b * p + j;
                    if (v_sum[i] > 1e-18) {
                        ++na;
                        s += s_sum[i];
                        v += v_sum[i];
                        q += s_sum[i] * s_sum[i] / std::max(v_sum[i], 1e-30);
                    }
                }
                df_m[j] = static_cast<double>(na - 1);
                q_m[j] = std::max(q - s * s / std::max(v, 1e-30), 0.0);
                const double zm = (df_m[j] >= 1.0)
                                      ? (q_m[j] - df_m[j]) / std::sqrt(std::max(2.0 * df_m[j], 1.0))
                                      : -1e9;
                const double zt = (df_tot[j] >= 1.0) ? (q_tot[j] - df_tot[j]) /
                                                           std::sqrt(std::max(2.0 * df_tot[j], 1.0))
                                                     : -1e9;
                if (zm > best_zm) {
                    best_zm = zm;
                    i_m = j;
                }
                if (zt > best_zt) {
                    best_zt = zt;
                    i_t = j;
                }
            }
            const std::size_t cand[2] = {std::min(i_m, i_t), std::max(i_m, i_t)};
            for (std::size_t cii = 0; cii < ((i_m == i_t) ? 1U : 2U); ++cii) {
                const std::size_t j = cand[cii];
                if (!(df_tot[j] >= 1.0 || df_m[j] >= 1.0)) {
                    continue;
                }
                nc_res[ci * 2U + cii] = {true, u_of(df_m[j], q_m[j], df_tot[j], q_tot[j]),
                                         num.feature[j], num.med[j]};
            }
        }
        for (const auto& c : nc_res) {
            if (c.valid && c.up > bu) {
                bu = c.up;
                out.u = c.up;
                out.is_cat = false;
                out.feature = c.feature;
                out.bin = c.bin;
                out.mask.clear();
            }
        }
    }

    // (cat, cat): map cs -> index in cc for row-major cat_mat lookup, parallelize pairs.
    std::vector<std::size_t> cs_ci(cs.size());
    for (std::size_t i = 0; i < cs.size(); ++i) {
        for (std::size_t ci = 0; ci < n_cc_cols; ++ci) {
            if (cc[ci] == cs[i]) {
                cs_ci[i] = ci;
                break;
            }
        }
    }
    struct CcPair {
        std::size_t ai;
        std::size_t bi;
    };
    std::vector<CcPair> pairs;
    pairs.reserve(n_cc);
    for (std::size_t ai = 0; ai < cs.size(); ++ai) {
        for (std::size_t bi = ai + 1U; bi < cs.size(); ++bi) {
            pairs.push_back({ai, bi});
        }
    }
    if (!pairs.empty()) {
        struct CcCand {
            bool valid = false;
            double up = -1.0;
            std::uint32_t f1 = 0U;
            std::vector<double> g_pool, v_pool, rv;
            std::size_t nb1 = 0U, nb2 = 0U;
        };
        std::vector<CcCand> cc_res(pairs.size());
        const bool fuse_cc = exp_fast::cfg().pairfast2 && (!mt || pairs.size() < 4U) && cs.size() >= 2U;
        if (fuse_cc) {
            // Single-pass fused (cat, cat): sweep each leaf's rows ONCE per outer ai,
            // accumulating AoS Cell{g, u, q} for all bi > ai simultaneously (L1d-hot).
            struct Cell {
                double g;
                double u;
                double q;
            };
            std::vector<std::size_t> pair_idx_base(cs.size(), 0U);
            std::size_t cur_pi = 0U;
            for (std::size_t ai = 0; ai < cs.size(); ++ai) {
                pair_idx_base[ai] = cur_pi;
                cur_pi += (cs.size() - 1U - ai);
            }
            const std::size_t np = pairs.size();
            std::vector<std::vector<double>> g_pools(np), v_pools(np);
            std::vector<double> q_tots(np, 0.0), df_tots(np, 0.0);
            for (std::size_t pi = 0; pi < np; ++pi) {
                const std::size_t nc2 = cats.nb[cs[pairs[pi].ai]] * cats.nb[cs[pairs[pi].bi]];
                g_pools[pi].assign(nc2, 0.0);
                v_pools[pi].assign(nc2, 0.0);
            }
            std::vector<std::size_t> c2_col(cs.size()), c2_nb(cs.size()), c2_off(cs.size());
            std::vector<Cell> cells;
            std::vector<double> rv, cv, rg, cg;
            for (std::size_t ai = 0; ai + 1U < cs.size(); ++ai) {
                const std::size_t c1 = cs_ci[ai];
                const std::size_t nb1 = cats.nb[cs[ai]];
                const std::size_t nbi = cs.size() - 1U - ai;
                std::size_t row_stride = 0U;
                for (std::size_t k = 0; k < nbi; ++k) {
                    const std::size_t bi = ai + 1U + k;
                    c2_col[k] = cs_ci[bi];
                    c2_nb[k] = cats.nb[cs[bi]];
                    c2_off[k] = row_stride;
                    row_stride += c2_nb[k];
                }
                cells.resize(nb1 * row_stride);
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    const auto& ld = ldata_p[l];
                    const std::size_t m = ld.rl.size();
                    if (m == 0U) {
                        continue;
                    }
                    std::fill(cells.begin(), cells.end(), Cell{0.0, 0.0, 0.0});
                    const std::uint8_t* cm = ld.cat_mat.data();
                    for (std::size_t r = 0; r < m; ++r) {
                        const std::uint8_t* row = cm + r * n_cc_cols;
                        Cell* base = cells.data() + static_cast<std::size_t>(row[c1]) * row_stride;
                        const double gv = ld.gr[r];
                        const double uv = ld.ur[r];
                        const double qv = ld.qr[r];
                        for (std::size_t k = 0; k < nbi; ++k) {
                            Cell& c = base[c2_off[k] + row[c2_col[k]]];
                            c.g += gv;
                            c.u += uv;
                            c.q += qv;
                        }
                    }
                    const double phi_l = phi[l];
                    for (std::size_t k = 0; k < nbi; ++k) {
                        const std::size_t pi = pair_idx_base[ai] + k;
                        const std::size_t nb2 = c2_nb[k];
                        const std::size_t off = c2_off[k];
                        double* g_pool = g_pools[pi].data();
                        double* v_pool = v_pools[pi].data();
                        rv.assign(nb1, 0.0);
                        cv.assign(nb2, 0.0);
                        rg.assign(nb1, 0.0);
                        cg.assign(nb2, 0.0);
                        double tv = 0.0;
                        double tg = 0.0;
                        int n_act = 0;
                        for (std::size_t a = 0; a < nb1; ++a) {
                            const Cell* cr = cells.data() + a * row_stride + off;
                            for (std::size_t b = 0; b < nb2; ++b) {
                                const std::size_t i = a * nb2 + b;
                                const double ga = cr[b].g;
                                const double va = std::max(phi_l * cr[b].u, cr[b].q);
                                g_pool[i] += ga;
                                v_pool[i] += va;
                                if (va > 1e-18) {
                                    ++n_act;
                                }
                                rv[a] += va;
                                cv[b] += va;
                                rg[a] += ga;
                                cg[b] += ga;
                                tv += va;
                                tg += ga;
                            }
                        }
                        if (n_act < 4 || tv <= 1e-18) {
                            continue;
                        }
                        const double gm = tg / tv;
                        int r_eff = 0;
                        int c_eff = 0;
                        for (std::size_t a = 0; a < nb1; ++a) {
                            r_eff += (rv[a] > 1e-18) ? 1 : 0;
                        }
                        for (std::size_t b = 0; b < nb2; ++b) {
                            c_eff += (cv[b] > 1e-18) ? 1 : 0;
                        }
                        const int df_l = std::max(n_act - r_eff - c_eff + 1, 0);
                        if (df_l < 1) {
                            continue;
                        }
                        double q = 0.0;
                        for (std::size_t a = 0; a < nb1; ++a) {
                            const double rm = (rv[a] > 1e-18) ? rg[a] / std::max(rv[a], 1e-30) : 0.0;
                            const Cell* cr = cells.data() + a * row_stride + off;
                            for (std::size_t b = 0; b < nb2; ++b) {
                                const double va = std::max(phi_l * cr[b].u, cr[b].q);
                                if (va > 1e-18) {
                                    const double cmv =
                                        (cv[b] > 1e-18) ? cg[b] / std::max(cv[b], 1e-30) : 0.0;
                                    const double res = cr[b].g - va * (rm + cmv - gm);
                                    q += res * res / std::max(va, 1e-30);
                                }
                            }
                        }
                        q_tots[pi] += q;
                        df_tots[pi] += static_cast<double>(df_l);
                    }
                }
            }
            for (std::size_t pi = 0; pi < np; ++pi) {
                const std::size_t ai = pairs[pi].ai;
                const std::size_t bi = pairs[pi].bi;
                const std::uint32_t f1 = cats.feature[cs[ai]];
                const std::size_t nb1 = cats.nb[cs[ai]];
                const std::size_t nb2 = cats.nb[cs[bi]];
                const auto& g_pool = g_pools[pi];
                const auto& v_pool = v_pools[pi];
                rv.assign(nb1, 0.0);
                cv.assign(nb2, 0.0);
                rg.assign(nb1, 0.0);
                cg.assign(nb2, 0.0);
                double tvp = 0.0;
                double tgp = 0.0;
                int n_actp = 0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    for (std::size_t b = 0; b < nb2; ++b) {
                        const std::size_t i = a * nb2 + b;
                        rv[a] += v_pool[i];
                        cv[b] += v_pool[i];
                        rg[a] += g_pool[i];
                        cg[b] += g_pool[i];
                        tvp += v_pool[i];
                        tgp += g_pool[i];
                        n_actp += (v_pool[i] > 1e-18) ? 1 : 0;
                    }
                }
                int r_effp = 0;
                int c_effp = 0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    r_effp += (rv[a] > 1e-18) ? 1 : 0;
                }
                for (std::size_t b = 0; b < nb2; ++b) {
                    c_effp += (cv[b] > 1e-18) ? 1 : 0;
                }
                const double df_m = (tvp > 1e-18)
                                        ? static_cast<double>(std::max(n_actp - r_effp - c_effp + 1, 0))
                                        : 0.0;
                double q_m = 0.0;
                if (df_m >= 1.0) {
                    const double gmp = tgp / tvp;
                    for (std::size_t a = 0; a < nb1; ++a) {
                        const double rm = (rv[a] > 1e-18) ? rg[a] / std::max(rv[a], 1e-30) : 0.0;
                        for (std::size_t b = 0; b < nb2; ++b) {
                            const std::size_t i = a * nb2 + b;
                            if (v_pool[i] > 1e-18) {
                                const double cmv =
                                    (cv[b] > 1e-18) ? cg[b] / std::max(cv[b], 1e-30) : 0.0;
                                const double res = g_pool[i] - v_pool[i] * (rm + cmv - gmp);
                                q_m += res * res / std::max(v_pool[i], 1e-30);
                            }
                        }
                    }
                }
                if (df_tots[pi] < 1.0 && df_m < 1.0) {
                    continue;
                }
                const double up = u_of(df_m, q_m, df_tots[pi], q_tots[pi]);
                if (df_m >= 1.0 && up > best_u) {
                    cc_res[pi].valid = true;
                    cc_res[pi].up = up;
                    cc_res[pi].f1 = f1;
                    cc_res[pi].nb1 = nb1;
                    cc_res[pi].nb2 = nb2;
                    cc_res[pi].g_pool = g_pool;
                    cc_res[pi].v_pool = v_pool;
                    cc_res[pi].rv = rv;
                }
            }
        } else {
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (mt && pairs.size() >= 4U)
        for (std::ptrdiff_t pis = 0; pis < static_cast<std::ptrdiff_t>(pairs.size()); ++pis) {
            const auto pi = static_cast<std::size_t>(pis);
            const std::size_t ai = pairs[pi].ai;
            const std::size_t bi = pairs[pi].bi;
            const std::size_t c1 = cs_ci[ai];
            const std::size_t c2 = cs_ci[bi];
            const std::uint32_t f1 = cats.feature[cs[ai]];
            const std::size_t nb1 = cats.nb[cs[ai]];
            const std::size_t nb2 = cats.nb[cs[bi]];
            const std::size_t nc2 = nb1 * nb2;
            thread_local std::vector<double> g_pool, v_pool, ga, vmo, vsn, va, rv, cv, rg, cg;
            g_pool.assign(nc2, 0.0);
            v_pool.assign(nc2, 0.0);
            ga.resize(nc2);
            vmo.resize(nc2);
            vsn.resize(nc2);
            va.resize(nc2);
            rv.resize(nb1);
            cv.resize(nb2);
            rg.resize(nb1);
            cg.resize(nb2);
            double q_tot = 0.0;
            double df_tot = 0.0;
            for (std::size_t l = 0; l < n_leaves; ++l) {
                const auto& ld = ldata_p[l];
                const std::size_t m = ld.rl.size();
                if (m == 0U) {
                    continue;
                }
                std::fill(ga.begin(), ga.end(), 0.0);
                std::fill(vmo.begin(), vmo.end(), 0.0);
                std::fill(vsn.begin(), vsn.end(), 0.0);
                const std::uint8_t* cm = ld.cat_mat.data();
                for (std::size_t r = 0; r < m; ++r) {
                    const std::uint8_t* row = cm + r * n_cc_cols;
                    const std::size_t i = static_cast<std::size_t>(row[c1]) * nb2 + row[c2];
                    const double gv = ld.gr[r];
                    ga[i] += gv;
                    vmo[i] += ld.ur[r];
                    vsn[i] += ld.qr[r];
                }
                int n_act = 0;
                const double phi_l = phi[l];
                for (std::size_t i = 0; i < nc2; ++i) {
                    va[i] = std::max(phi_l * vmo[i], vsn[i]);
                    g_pool[i] += ga[i];
                    v_pool[i] += va[i];
                    n_act += (va[i] > 1e-18) ? 1 : 0;
                }
                if (n_act < 4) {
                    continue;
                }
                std::fill(rv.begin(), rv.end(), 0.0);
                std::fill(cv.begin(), cv.end(), 0.0);
                std::fill(rg.begin(), rg.end(), 0.0);
                std::fill(cg.begin(), cg.end(), 0.0);
                double tv = 0.0;
                double tg = 0.0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    for (std::size_t b = 0; b < nb2; ++b) {
                        const std::size_t i = a * nb2 + b;
                        rv[a] += va[i];
                        cv[b] += va[i];
                        rg[a] += ga[i];
                        cg[b] += ga[i];
                        tv += va[i];
                        tg += ga[i];
                    }
                }
                if (tv <= 1e-18) {
                    continue;
                }
                const double gm = tg / tv;
                double q = 0.0;
                int r_eff = 0;
                int c_eff = 0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    r_eff += (rv[a] > 1e-18) ? 1 : 0;
                }
                for (std::size_t b = 0; b < nb2; ++b) {
                    c_eff += (cv[b] > 1e-18) ? 1 : 0;
                }
                for (std::size_t a = 0; a < nb1; ++a) {
                    const double rm = (rv[a] > 1e-18) ? rg[a] / std::max(rv[a], 1e-30) : 0.0;
                    for (std::size_t b = 0; b < nb2; ++b) {
                        const std::size_t i = a * nb2 + b;
                        if (va[i] > 1e-18) {
                            const double cmv =
                                (cv[b] > 1e-18) ? cg[b] / std::max(cv[b], 1e-30) : 0.0;
                            const double res = ga[i] - va[i] * (rm + cmv - gm);
                            q += res * res / std::max(va[i], 1e-30);
                        }
                    }
                }
                const int df_l = std::max(n_act - r_eff - c_eff + 1, 0);
                if (df_l >= 1) {
                    q_tot += q;
                    df_tot += static_cast<double>(df_l);
                }
            }
            std::fill(rv.begin(), rv.end(), 0.0);
            std::fill(cv.begin(), cv.end(), 0.0);
            std::fill(rg.begin(), rg.end(), 0.0);
            std::fill(cg.begin(), cg.end(), 0.0);
            double tvp = 0.0;
            double tgp = 0.0;
            int n_actp = 0;
            for (std::size_t a = 0; a < nb1; ++a) {
                for (std::size_t b = 0; b < nb2; ++b) {
                    const std::size_t i = a * nb2 + b;
                    rv[a] += v_pool[i];
                    cv[b] += v_pool[i];
                    rg[a] += g_pool[i];
                    cg[b] += g_pool[i];
                    tvp += v_pool[i];
                    tgp += g_pool[i];
                    n_actp += (v_pool[i] > 1e-18) ? 1 : 0;
                }
            }
            int r_effp = 0;
            int c_effp = 0;
            for (std::size_t a = 0; a < nb1; ++a) {
                r_effp += (rv[a] > 1e-18) ? 1 : 0;
            }
            for (std::size_t b = 0; b < nb2; ++b) {
                c_effp += (cv[b] > 1e-18) ? 1 : 0;
            }
            const double df_m = (tvp > 1e-18)
                                    ? static_cast<double>(std::max(n_actp - r_effp - c_effp + 1, 0))
                                    : 0.0;
            double q_m = 0.0;
            if (df_m >= 1.0) {
                const double gmp = tgp / tvp;
                for (std::size_t a = 0; a < nb1; ++a) {
                    const double rm = (rv[a] > 1e-18) ? rg[a] / std::max(rv[a], 1e-30) : 0.0;
                    for (std::size_t b = 0; b < nb2; ++b) {
                        const std::size_t i = a * nb2 + b;
                        if (v_pool[i] > 1e-18) {
                            const double cmv =
                                (cv[b] > 1e-18) ? cg[b] / std::max(cv[b], 1e-30) : 0.0;
                            const double res = g_pool[i] - v_pool[i] * (rm + cmv - gmp);
                            q_m += res * res / std::max(v_pool[i], 1e-30);
                        }
                    }
                }
            }
            if (df_tot < 1.0 && df_m < 1.0) {
                continue;
            }
            const double up = u_of(df_m, q_m, df_tot, q_tot);
            if (df_m >= 1.0 && up > best_u) {
                cc_res[pi].valid = true;
                cc_res[pi].up = up;
                cc_res[pi].f1 = f1;
                cc_res[pi].nb1 = nb1;
                cc_res[pi].nb2 = nb2;
                cc_res[pi].g_pool = g_pool;
                cc_res[pi].v_pool = v_pool;
                cc_res[pi].rv = rv;
            }
        }
        }
        // Only compute SVD mask for the winning (cat, cat) pair!
        for (const auto& c : cc_res) {
            if (!c.valid || !(c.up > bu)) {
                continue;
            }
            const std::size_t nb1 = c.nb1;
            const std::size_t nb2 = c.nb2;
            const std::size_t nc2 = nb1 * nb2;
            std::vector<double> rv(nb1, 0.0), cv(nb2, 0.0), rg(nb1, 0.0), cg(nb2, 0.0);
            double tvp = 0.0, tgp = 0.0;
            for (std::size_t a = 0; a < nb1; ++a) {
                for (std::size_t b = 0; b < nb2; ++b) {
                    const std::size_t i = a * nb2 + b;
                    rv[a] += c.v_pool[i];
                    cv[b] += c.v_pool[i];
                    rg[a] += c.g_pool[i];
                    cg[b] += c.g_pool[i];
                    tvp += c.v_pool[i];
                    tgp += c.g_pool[i];
                }
            }
            const double gmp = tgp / tvp;
            std::vector<double> rs(nc2, 0.0), rn(nb1, 0.0);
            for (std::size_t a = 0; a < nb1; ++a) {
                const double rm = (rv[a] > 1e-18) ? rg[a] / std::max(rv[a], 1e-30) : 0.0;
                for (std::size_t b = 0; b < nb2; ++b) {
                    const std::size_t i = a * nb2 + b;
                    if (c.v_pool[i] > 1e-18) {
                        const double cmv = (cv[b] > 1e-18) ? cg[b] / std::max(cv[b], 1e-30) : 0.0;
                        const double res = c.g_pool[i] - c.v_pool[i] * (rm + cmv - gmp);
                        rs[i] = res / std::sqrt(std::max(c.v_pool[i], 1e-30));
                        rn[a] += rs[i] * rs[i];
                    }
                }
            }
            std::size_t a0 = 0U;
            for (std::size_t a = 1; a < nb1; ++a) {
                if (rn[a] > rn[a0]) {
                    a0 = a;
                }
            }
            std::vector<double> vl(nb1, 0.0), vr(nb2), vl2(nb1);
            vl[a0] = 1.0;
            for (int it = 0; it < 5; ++it) {
                double nr = 0.0;
                for (std::size_t b = 0; b < nb2; ++b) {
                    double s = 0.0;
                    for (std::size_t a = 0; a < nb1; ++a) {
                        s += rs[a * nb2 + b] * vl[a];
                    }
                    vr[b] = s;
                    nr += s * s;
                }
                nr = std::sqrt(nr);
                if (nr <= 1e-15) {
                    break;
                }
                double nl = 0.0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    double s = 0.0;
                    for (std::size_t b = 0; b < nb2; ++b) {
                        s += rs[a * nb2 + b] * (vr[b] / nr);
                    }
                    vl2[a] = s;
                    nl += s * s;
                }
                nl = std::sqrt(nl);
                if (nl <= 1e-15) {
                    break;
                }
                for (std::size_t a = 0; a < nb1; ++a) {
                    vl[a] = vl2[a] / nl;
                }
            }
            std::vector<double> used_v;
            for (std::size_t a = 0; a < nb1; ++a) {
                if (rv[a] > 1e-18) {
                    used_v.push_back(vl[a]);
                }
            }
            const double med = median_of(used_v);
            std::vector<std::uint8_t> mask(nb1, 0U);
            std::size_t n_in = 0U;
            for (std::size_t a = 0; a < nb1; ++a) {
                if (rv[a] > 1e-18 && vl[a] <= med) {
                    mask[a] = 1U;
                    ++n_in;
                }
            }
            if (n_in > 0U && n_in < used_v.size()) {
                bu = c.up;
                out.u = c.up;
                out.is_cat = true;
                out.feature = c.f1;
                out.mask = std::move(mask);
            }
        }
    }
    (void)code;
    return out;
}

/// cats: the categorical columns in feature order (3..32 categories, the first 16 are screened).
/// best_u: the (num, num) screen's best U (exp_pair::screen's Seed::u), which a (num, cat) or
/// (cat, cat) pair must beat strictly (the prototype's order).
inline Result screen(const exp_pair::Columns& num, const CatCols& cats, const std::uint8_t* bins,
                     std::size_t n, const std::uint32_t* rows, bool is_contiguous,
                     std::size_t n_root, const LeafId* leaf_ids, std::size_t n_leaves,
                     const float* g, const float* u, const double* phi, const std::int32_t* leaf_c,
                     std::int32_t min_c, double best_u, int n_threads = 0) {
    if (exp_fast::cfg().pairfast) {
        return screen_fast(num, cats, bins, n, rows, is_contiguous, n_root, leaf_ids, n_leaves, g,
                           u, phi, leaf_c, min_c, best_u, n_threads);
    }
    Result out;
    const std::size_t p = num.feature.size();
    std::vector<std::size_t> cc; // (num, cat) columns: <= 32 categories, first 16
    std::vector<std::size_t> cs; // (cat, cat) columns: <= 16 categories, first 12
    for (std::size_t k = 0; k < cats.feature.size(); ++k) {
        if (cats.n_cats[k] >= 3U && cats.n_cats[k] <= 32U && cc.size() < 16U) {
            cc.push_back(k);
        }
    }
    for (const std::size_t k : cc) {
        if (cats.n_cats[k] <= 16U && cs.size() < 12U) {
            cs.push_back(k);
        }
    }
    const std::size_t n_nc = p * cc.size();
    const std::size_t n_cc = (cs.size() >= 2U) ? cs.size() * (cs.size() - 1U) / 2U : 0U;
    out.n_pairs = n_nc + n_cc;
    if (out.n_pairs == 0U) {
        return out;
    }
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
        if (leaf_c[l] >= c_min && phi[l] > 0.0 && (g[t] != 0.0F || u[t] != 0.0F)) {
            lr[l].push_back(static_cast<std::uint32_t>(t));
        }
    }
    const auto code = [&](std::uint32_t f, std::uint32_t t) {
        return bins[static_cast<std::size_t>(f) * n + (is_contiguous ? t : rows[t])];
    };
    double bu = best_u;
    // Per leaf: centred g and centred median signs (row-major, m x p).
    std::vector<std::vector<double>> gl(n_leaves);
    std::vector<std::vector<double>> ml(n_leaves);
    for (std::size_t l = 0; l < n_leaves; ++l) {
        const auto& rl = lr[l];
        if (rl.empty()) {
            continue;
        }
        const std::size_t m = rl.size();
        double gm = 0.0;
        for (const std::uint32_t t : rl) {
            gm += static_cast<double>(g[t]);
        }
        gm /= static_cast<double>(m);
        gl[l].resize(m);
        for (std::size_t r = 0; r < m; ++r) {
            gl[l][r] = static_cast<double>(g[rl[r]]) - gm;
        }
        if (n_nc == 0U) {
            continue;
        }
        ml[l].resize(m * p);
        for (std::size_t j = 0; j < p; ++j) {
            const std::uint8_t med = num.med[j];
            const std::uint8_t nanb = num.nan_bin[j];
            std::int64_t ssum = 0;
            for (std::size_t r = 0; r < m; ++r) {
                const std::uint8_t b = code(num.feature[j], rl[r]);
                const int sv = (b > med && b != nanb) ? 1 : -1;
                ml[l][r * p + j] = sv;
                ssum += sv;
            }
            const double mean = static_cast<double>(ssum) / static_cast<double>(m);
            for (std::size_t r = 0; r < m; ++r) {
                ml[l][r * p + j] -= mean;
            }
        }
    }
    // (num, cat)
    for (const std::size_t k : cc) {
        if (p == 0U) {
            break;
        }
        const std::uint32_t fc = cats.feature[k];
        const std::size_t nbc = cats.nb[k];
        std::vector<double> s_sum(nbc * p, 0.0);
        std::vector<double> v_sum(nbc * p, 0.0);
        std::vector<double> q_tot(p, 0.0);
        std::vector<double> df_tot(p, 0.0);
        std::vector<double> sl(nbc * p);
        std::vector<double> vm(nbc * p);
        std::vector<double> vs(nbc * p);
        for (std::size_t l = 0; l < n_leaves; ++l) {
            const auto& rl = lr[l];
            if (rl.empty()) {
                continue;
            }
            std::fill(sl.begin(), sl.end(), 0.0);
            std::fill(vm.begin(), vm.end(), 0.0);
            std::fill(vs.begin(), vs.end(), 0.0);
            for (std::size_t r = 0; r < rl.size(); ++r) {
                const std::size_t b = code(fc, rl[r]);
                const double gv = gl[l][r];
                const double uv = static_cast<double>(u[rl[r]]);
                const double gg = gv * gv;
                const double* mr = ml[l].data() + r * p;
                double* sp = sl.data() + b * p;
                double* vmp = vm.data() + b * p;
                double* vsp = vs.data() + b * p;
                for (std::size_t j = 0; j < p; ++j) {
                    const double m2 = mr[j] * mr[j];
                    sp[j] += mr[j] * gv;
                    vmp[j] += m2 * uv;
                    vsp[j] += m2 * gg;
                }
            }
            for (std::size_t j = 0; j < p; ++j) {
                double s_col = 0.0;
                double v_col = 0.0;
                double q = 0.0;
                int na = 0;
                for (std::size_t b = 0; b < nbc; ++b) {
                    const std::size_t i = b * p + j;
                    const double v = std::max(phi[l] * vm[i], vs[i]);
                    if (v > 1e-18) {
                        ++na;
                        s_col += sl[i];
                        v_col += v;
                        q += sl[i] * sl[i] / std::max(v, 1e-30);
                        s_sum[i] += sl[i];
                        v_sum[i] += v;
                    }
                }
                q -= s_col * s_col / std::max(v_col, 1e-30);
                if (na - 1 >= 1) {
                    q_tot[j] += std::max(q, 0.0);
                    df_tot[j] += static_cast<double>(na - 1);
                }
            }
        }
        std::vector<double> q_m(p, 0.0);
        std::vector<double> df_m(p, 0.0);
        std::size_t i_m = 0U;
        std::size_t i_t = 0U;
        double best_zm = -std::numeric_limits<double>::infinity();
        double best_zt = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < p; ++j) {
            double s = 0.0;
            double v = 0.0;
            double q = 0.0;
            int na = 0;
            for (std::size_t b = 0; b < nbc; ++b) {
                const std::size_t i = b * p + j;
                if (v_sum[i] > 1e-18) {
                    ++na;
                    s += s_sum[i];
                    v += v_sum[i];
                    q += s_sum[i] * s_sum[i] / std::max(v_sum[i], 1e-30);
                }
            }
            df_m[j] = static_cast<double>(na - 1);
            q_m[j] = std::max(q - s * s / std::max(v, 1e-30), 0.0);
            const double zm = (df_m[j] >= 1.0)
                                  ? (q_m[j] - df_m[j]) / std::sqrt(std::max(2.0 * df_m[j], 1.0))
                                  : -1e9;
            const double zt = (df_tot[j] >= 1.0) ? (q_tot[j] - df_tot[j]) /
                                                       std::sqrt(std::max(2.0 * df_tot[j], 1.0))
                                                 : -1e9;
            if (zm > best_zm) {
                best_zm = zm;
                i_m = j;
            }
            if (zt > best_zt) {
                best_zt = zt;
                i_t = j;
            }
        }
        const std::size_t cand[2] = {std::min(i_m, i_t), std::max(i_m, i_t)};
        for (std::size_t ci = 0; ci < ((i_m == i_t) ? 1U : 2U); ++ci) {
            const std::size_t j = cand[ci];
            if (!(df_tot[j] >= 1.0 || df_m[j] >= 1.0)) {
                continue;
            }
            const double up = u_of(df_m[j], q_m[j], df_tot[j], q_tot[j]);
            if (up > bu) {
                bu = up;
                out.u = up;
                out.is_cat = false;
                out.feature = num.feature[j];
                out.bin = num.med[j];
                out.mask.clear();
            }
        }
    }
    // (cat, cat)
    for (std::size_t ai = 0; ai < cs.size(); ++ai) {
        const std::uint32_t f1 = cats.feature[cs[ai]];
        const std::size_t nb1 = cats.nb[cs[ai]];
        for (std::size_t bi = ai + 1U; bi < cs.size(); ++bi) {
            const std::uint32_t f2 = cats.feature[cs[bi]];
            const std::size_t nb2 = cats.nb[cs[bi]];
            const std::size_t nc2 = nb1 * nb2;
            double q_tot = 0.0;
            double df_tot = 0.0;
            std::vector<double> g_pool(nc2, 0.0);
            std::vector<double> v_pool(nc2, 0.0);
            std::vector<double> ga(nc2);
            std::vector<double> vmo(nc2);
            std::vector<double> vsn(nc2);
            std::vector<double> va(nc2);
            std::vector<double> rv(nb1);
            std::vector<double> cv(nb2);
            std::vector<double> rg(nb1);
            std::vector<double> cg(nb2);
            for (std::size_t l = 0; l < n_leaves; ++l) {
                const auto& rl = lr[l];
                if (rl.empty()) {
                    continue;
                }
                std::fill(ga.begin(), ga.end(), 0.0);
                std::fill(vmo.begin(), vmo.end(), 0.0);
                std::fill(vsn.begin(), vsn.end(), 0.0);
                for (std::size_t r = 0; r < rl.size(); ++r) {
                    const std::size_t i =
                        static_cast<std::size_t>(code(f1, rl[r])) * nb2 + code(f2, rl[r]);
                    const double gv = gl[l][r];
                    ga[i] += gv;
                    vmo[i] += static_cast<double>(u[rl[r]]);
                    vsn[i] += gv * gv;
                }
                int n_act = 0;
                for (std::size_t i = 0; i < nc2; ++i) {
                    va[i] = std::max(phi[l] * vmo[i], vsn[i]);
                    g_pool[i] += ga[i];
                    v_pool[i] += va[i];
                    n_act += (va[i] > 1e-18) ? 1 : 0;
                }
                if (n_act < 4) {
                    continue;
                }
                std::fill(rv.begin(), rv.end(), 0.0);
                std::fill(cv.begin(), cv.end(), 0.0);
                std::fill(rg.begin(), rg.end(), 0.0);
                std::fill(cg.begin(), cg.end(), 0.0);
                double tv = 0.0;
                double tg = 0.0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    for (std::size_t b = 0; b < nb2; ++b) {
                        const std::size_t i = a * nb2 + b;
                        rv[a] += va[i];
                        cv[b] += va[i];
                        rg[a] += ga[i];
                        cg[b] += ga[i];
                        tv += va[i];
                        tg += ga[i];
                    }
                }
                if (tv <= 1e-18) {
                    continue;
                }
                const double gm = tg / tv;
                double q = 0.0;
                int r_eff = 0;
                int c_eff = 0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    r_eff += (rv[a] > 1e-18) ? 1 : 0;
                }
                for (std::size_t b = 0; b < nb2; ++b) {
                    c_eff += (cv[b] > 1e-18) ? 1 : 0;
                }
                for (std::size_t a = 0; a < nb1; ++a) {
                    const double rm = (rv[a] > 1e-18) ? rg[a] / std::max(rv[a], 1e-30) : 0.0;
                    for (std::size_t b = 0; b < nb2; ++b) {
                        const std::size_t i = a * nb2 + b;
                        if (va[i] > 1e-18) {
                            const double cm =
                                (cv[b] > 1e-18) ? cg[b] / std::max(cv[b], 1e-30) : 0.0;
                            const double res = ga[i] - va[i] * (rm + cm - gm);
                            q += res * res / std::max(va[i], 1e-30);
                        }
                    }
                }
                const int df_l = std::max(n_act - r_eff - c_eff + 1, 0);
                if (df_l >= 1) {
                    q_tot += q;
                    df_tot += static_cast<double>(df_l);
                }
            }
            // Pooled over the leaves.
            std::fill(rv.begin(), rv.end(), 0.0);
            std::fill(cv.begin(), cv.end(), 0.0);
            std::fill(rg.begin(), rg.end(), 0.0);
            std::fill(cg.begin(), cg.end(), 0.0);
            double tvp = 0.0;
            double tgp = 0.0;
            int n_actp = 0;
            for (std::size_t a = 0; a < nb1; ++a) {
                for (std::size_t b = 0; b < nb2; ++b) {
                    const std::size_t i = a * nb2 + b;
                    rv[a] += v_pool[i];
                    cv[b] += v_pool[i];
                    rg[a] += g_pool[i];
                    cg[b] += g_pool[i];
                    tvp += v_pool[i];
                    tgp += g_pool[i];
                    n_actp += (v_pool[i] > 1e-18) ? 1 : 0;
                }
            }
            int r_effp = 0;
            int c_effp = 0;
            for (std::size_t a = 0; a < nb1; ++a) {
                r_effp += (rv[a] > 1e-18) ? 1 : 0;
            }
            for (std::size_t b = 0; b < nb2; ++b) {
                c_effp += (cv[b] > 1e-18) ? 1 : 0;
            }
            const double df_m = (tvp > 1e-18)
                                    ? static_cast<double>(std::max(n_actp - r_effp - c_effp + 1, 0))
                                    : 0.0;
            double q_m = 0.0;
            std::vector<double> res_p;
            if (df_m >= 1.0) {
                res_p.assign(nc2, 0.0);
                const double gmp = tgp / tvp;
                for (std::size_t a = 0; a < nb1; ++a) {
                    const double rm = (rv[a] > 1e-18) ? rg[a] / std::max(rv[a], 1e-30) : 0.0;
                    for (std::size_t b = 0; b < nb2; ++b) {
                        const std::size_t i = a * nb2 + b;
                        if (v_pool[i] > 1e-18) {
                            const double cm =
                                (cv[b] > 1e-18) ? cg[b] / std::max(cv[b], 1e-30) : 0.0;
                            res_p[i] = g_pool[i] - v_pool[i] * (rm + cm - gmp);
                            q_m += res_p[i] * res_p[i] / std::max(v_pool[i], 1e-30);
                        }
                    }
                }
            }
            if (df_tot < 1.0 && df_m < 1.0) {
                continue;
            }
            const double up = u_of(df_m, q_m, df_tot, q_tot);
            if (!(up > bu) || res_p.empty()) {
                continue;
            }
            // Leading left singular vector of the standardized pooled residuals.
            std::vector<double> rs(nc2, 0.0);
            std::vector<double> rn(nb1, 0.0);
            for (std::size_t a = 0; a < nb1; ++a) {
                for (std::size_t b = 0; b < nb2; ++b) {
                    const std::size_t i = a * nb2 + b;
                    rs[i] = (v_pool[i] > 1e-18) ? res_p[i] / std::sqrt(std::max(v_pool[i], 1e-30))
                                                : 0.0;
                    rn[a] += rs[i] * rs[i];
                }
            }
            std::size_t a0 = 0U;
            for (std::size_t a = 1; a < nb1; ++a) {
                if (rn[a] > rn[a0]) {
                    a0 = a;
                }
            }
            std::vector<double> vl(nb1, 0.0);
            std::vector<double> vr(nb2);
            std::vector<double> vl2(nb1);
            vl[a0] = 1.0;
            for (int it = 0; it < 5; ++it) {
                double nr = 0.0;
                for (std::size_t b = 0; b < nb2; ++b) {
                    double s = 0.0;
                    for (std::size_t a = 0; a < nb1; ++a) {
                        s += rs[a * nb2 + b] * vl[a];
                    }
                    vr[b] = s;
                    nr += s * s;
                }
                nr = std::sqrt(nr);
                if (nr <= 1e-15) {
                    break;
                }
                double nl = 0.0;
                for (std::size_t a = 0; a < nb1; ++a) {
                    double s = 0.0;
                    for (std::size_t b = 0; b < nb2; ++b) {
                        s += rs[a * nb2 + b] * (vr[b] / nr);
                    }
                    vl2[a] = s;
                    nl += s * s;
                }
                nl = std::sqrt(nl);
                if (nl <= 1e-15) {
                    break;
                }
                for (std::size_t a = 0; a < nb1; ++a) {
                    vl[a] = vl2[a] / nl;
                }
            }
            std::vector<double> used_v;
            for (std::size_t a = 0; a < nb1; ++a) {
                if (rv[a] > 1e-18) {
                    used_v.push_back(vl[a]);
                }
            }
            const double med = median_of(used_v);
            std::vector<std::uint8_t> mask(nb1, 0U);
            std::size_t n_in = 0U;
            for (std::size_t a = 0; a < nb1; ++a) {
                if (rv[a] > 1e-18 && vl[a] <= med) {
                    mask[a] = 1U;
                    ++n_in;
                }
            }
            if (n_in > 0U && n_in < used_v.size()) {
                bu = up;
                out.u = up;
                out.is_cat = true;
                out.feature = f1;
                out.mask = std::move(mask);
            }
        }
    }
    return out;
}

} // namespace miter::exp_paircat
