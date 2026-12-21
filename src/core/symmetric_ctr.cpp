// Symmetric trees: CatBoost-style CTR splits (target statistics over categorical combinations).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "core/categorical.hpp"
#include "core/exp_fast.hpp"
#include "core/rng.hpp"
#include "core/symmetric_internal.hpp"
#include "core/tree_learner.hpp"
#include "data/quantizer.hpp"
#include "model/evaluator.hpp"
#include "util/fast_div.hpp"
#include "util/threading.hpp"

namespace miter::sym_detail {

namespace {

struct CtrMissGroup {
    std::size_t proj_idx = 0;
    bool need_tm = false;
    bool need_cnt = false;
    std::vector<CtrCachedCol> tm_cols;
    CtrCachedCol cnt_col;
};

struct CtrScoreJob {
    std::size_t proj_idx = 0;
    CtrKind kind = CtrKind::TargetMean;
    std::uint8_t prior_id = 0;
    double prior_value = 0.0;
    const CtrCachedCol* col = nullptr;
};

// MITER_EXP_EBCAT=ctr=trend: one CTR job scored on an empirical-Bayes meta-regression of its bins.
// A CTR column is ordered (its value estimates the target mean), so the prior of a bin's true
// gradient mean is the leaf's h-weighted line in the bin's CTR value x_b (mid-point of its borders;
// the two end bins extend the neighbouring gap), not the leaf mean the exchangeable `ctr` token
// uses:
//   m_lb = G_l / H_l + beta_l (x_b - xbar_l), tau2 = ebcat_tau2_trend (DL on the residuals).
// Each bin's sum is shrunk toward its point on the line (ebcat_shrunk_g with m = m_lb) and, with
// MITER_EXP_UGAIN, carries its posterior variance as minus its Q (as `ctr`). The fitted slope is
// itself noise: the deviation of a threshold's left sum from the line is beta_l S_l with
// S_l = sum_{b <= t} h_b (x_b - xbar_l), whose sampling variance v_l S_l^2 / Sxx_l is charged to
// both children, so the trend's part of the gain is scored by the unbiased (beta^2 - v / Sxx) S^2
// (1 / H_L + 1 / H_R): a slope indistinguishable from 0 earns nothing. There is no early exit at
// tau2 = 0: the bins then sit on the line and only the (charged) trend can split.
template <typename BinT>
double ebcat_tau2_trend_t(const BinT* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                          const std::int32_t* leaf_c, const double* x, const double* v_leaf,
                          double* m_out, double* beta_out, double* xbar_out,
                          double* sxx_out) noexcept {
    double q_dl = 0.0;
    double df = 0.0;
    double w_sum = 0.0;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        m_out[l] = 0.0;
        beta_out[l] = 0.0;
        xbar_out[l] = 0.0;
        sxx_out[l] = 0.0;
        if (leaf_c != nullptr && leaf_c[l] <= 0) {
            continue;
        }
        const BinT* lb = fh + l * stride;
        double gl = 0.0;
        double hl = 0.0;
        double hx = 0.0;
        double h2 = 0.0;
        int used = 0;
        for (std::size_t b = 0; b < nb; ++b) {
            const double hv = static_cast<double>(lb[b].h);
            if (lb[b].c > 0 && hv > 0.0) {
                gl += static_cast<double>(lb[b].g);
                hl += hv;
                hx += hv * x[b];
                h2 += hv * hv;
                ++used;
            }
        }
        if (used == 0 || !(hl > 0.0)) {
            continue;
        }
        const double m = gl / hl;
        const double xbar = hx / hl;
        double sxx = 0.0;
        double sxy = 0.0;
        double h2dx2 = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            const double hv = static_cast<double>(lb[b].h);
            if (lb[b].c > 0 && hv > 0.0) {
                const double dx = x[b] - xbar;
                sxx += hv * dx * dx;
                sxy += dx * (static_cast<double>(lb[b].g) - hv * m);
                h2dx2 += hv * hv * dx * dx;
            }
        }
        const bool line = used >= 2 && sxx > 0.0 && std::isfinite(sxx);
        const double beta = line ? sxy / sxx : 0.0;
        m_out[l] = m;
        beta_out[l] = beta;
        xbar_out[l] = xbar;
        sxx_out[l] = line ? sxx : 0.0;
        const double vl = v_leaf[l];
        if (!(vl > 0.0) || !std::isfinite(vl)) {
            continue;
        }
        double dl = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            const double hv = static_cast<double>(lb[b].h);
            if (lb[b].c > 0 && hv > 0.0) {
                const double r = static_cast<double>(lb[b].g) / hv - m - beta * (x[b] - xbar);
                dl += hv * r * r;
            }
        }
        const double wl = hl - h2 / hl - (line ? h2dx2 / sxx : 0.0);
        q_dl += dl / vl;
        df += static_cast<double>(used - (line ? 2 : 1));
        w_sum += std::max(wl, 0.0) / vl;
    }
    if (!(w_sum > 0.0)) {
        return 0.0;
    }
    const double tau2 = (q_dl - df) / w_sum;
    return (tau2 > 0.0 && std::isfinite(tau2)) ? tau2 : 0.0;
}

template <typename BinT>
CtrSplitCandidate score_ctr_job_trend_t(const BinT* hist_f, std::size_t stride, std::uint16_t nb,
                                        const float* borders, std::size_t n_leaves,
                                        const double* leaf_h, const std::int32_t* leaf_c,
                                        const double* eb_v, bool ug, double lam, double min_h,
                                        std::int32_t min_c, double min_gain, double denom,
                                        const CtrScoreJob& job, const CtrProjection& proj) {
    CtrSplitCandidate cand;
    if (nb == 0U || stride != static_cast<std::size_t>(nb) + 1U) {
        return cand;
    }
    std::array<double, 256> xb{};
    for (std::size_t b = 0; b < stride; ++b) {
        if (nb == 1U) {
            xb[b] = static_cast<double>(b);
        } else if (b == 0U) {
            const double b0 = borders[0];
            xb[b] = b0 - 0.5 * (static_cast<double>(borders[1]) - b0);
        } else if (b == nb) {
            const double bl = borders[nb - 1U];
            xb[b] = bl + 0.5 * (bl - static_cast<double>(borders[nb - 2U]));
        } else {
            xb[b] = 0.5 * (static_cast<double>(borders[b - 1U]) + static_cast<double>(borders[b]));
        }
    }
    LeafBuf<double> m(leaf_buf_n(n_leaves));
    LeafBuf<double> beta(leaf_buf_n(n_leaves));
    LeafBuf<double> xbar(leaf_buf_n(n_leaves));
    LeafBuf<double> sxx(leaf_buf_n(n_leaves));
    const double tau2 = ebcat_tau2_trend_t<BinT>(hist_f, n_leaves, stride, stride, leaf_c,
                                                 xb.data(), eb_v, m, beta, xbar, sxx);
    thread_local std::vector<double> tls_sg, tls_pv;
    const std::size_t cells = n_leaves * stride;
    tls_sg.resize(cells);
    tls_pv.resize(cells);
    LeafBuf<double> lg(leaf_buf_n(n_leaves));
    LeafBuf<double> lq(leaf_buf_n(n_leaves));
    LeafBuf<double> ps(leaf_buf_n(n_leaves));
    double ps_abs = 0.0;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        lg[l] = 0.0;
        lq[l] = 0.0;
        ps[l] = 0.0;
        if (leaf_c[l] <= 0) {
            continue;
        }
        const double vl = eb_v[l];
        const bool pos_v = vl > 0.0;
        const double ml = m[l];
        const double bl = beta[l];
        const double xl = xbar[l];
        const BinT* hp = hist_f + l * stride;
        double* sgp = tls_sg.data() + l * stride;
        double* pvp = tls_pv.data() + l * stride;
        double gl_tot = 0.0;
        double ql_tot = 0.0;
        for (std::size_t b = 0; b < stride; ++b) {
            const BinT& hb = hp[b];
            if (hb.c > 0) {
                const double gv = static_cast<double>(hb.g);
                const double hv = static_cast<double>(hb.h);
                const double sv =
                    pos_v ? ebcat_shrunk_g(gv, hv, ml + bl * (xb[b] - xl), tau2, vl) : gv;
                const double pv = (ug && pos_v) ? ebcat_post_var(hv, tau2, vl) : 0.0;
                sgp[b] = sv;
                pvp[b] = pv;
                gl_tot += sv;
                ql_tot -= pv;
            } else {
                sgp[b] = 0.0;
                pvp[b] = 0.0;
            }
        }
        lg[l] = gl_tot;
        lq[l] = ql_tot;
        if ((leaf_h[l] + lam) > 0.0) {
            ps[l] = (gl_tot * gl_tot - ql_tot) / (leaf_h[l] + lam);
        }
        ps_abs += std::fabs(ps[l]);
    }
    LeafBuf<double> gl(leaf_buf_n(n_leaves));
    LeafBuf<double> hl(leaf_buf_n(n_leaves));
    LeafBuf<double> ql(leaf_buf_n(n_leaves));
    LeafBuf<double> sl(leaf_buf_n(n_leaves));
    LeafBuf<std::int32_t> cl(leaf_buf_n(n_leaves));
    std::memset(gl.data(), 0, n_leaves * sizeof(double));
    std::memset(hl.data(), 0, n_leaves * sizeof(double));
    std::memset(ql.data(), 0, n_leaves * sizeof(double));
    std::memset(sl.data(), 0, n_leaves * sizeof(double));
    std::memset(cl.data(), 0, n_leaves * sizeof(std::int32_t));
    const double gain_floor_ps = 1e-12 * ps_abs;
    for (std::uint16_t b = 0U; b < nb; ++b) {
        const double xbb = xb[b];
        double gain = 0.0;
        bool any = false;
        bool bad = false;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            const BinT& hb = hist_f[l * stride + b];
            if (leaf_c[l] > 0 && hb.c > 0) {
                const double hv = static_cast<double>(hb.h);
                gl[l] += tls_sg[l * stride + b];
                if (ug) {
                    ql[l] -= tls_pv[l * stride + b];
                }
                if (hv > 0.0) {
                    sl[l] += hv * (xbb - xbar[l]);
                }
                hl[l] += hv;
                cl[l] += hb.c;
            }
            if (bad || leaf_c[l] <= 1) {
                continue;
            }
            const std::int32_t c_l = cl[l];
            const std::int32_t c_r = leaf_c[l] - c_l;
            if (c_l <= 0 || c_r <= 0) {
                continue;
            }
            if (c_l < min_c || c_r < min_c) {
                bad = true;
                continue;
            }
            const double h_l = hl[l];
            const double h_r = leaf_h[l] - h_l;
            if (h_l < min_h || h_r < min_h) {
                if (h_l <= 0.0 || h_r <= 1e-12 * leaf_h[l]) {
                    continue;
                }
                bad = true;
                continue;
            }
            const double g_l = gl[l];
            const double g_r = lg[l] - g_l;
            const double q_l = ql[l];
            const double q_r = lq[l] - q_l;
            const double charge =
                (sxx[l] > 0.0 && eb_v[l] > 0.0) ? eb_v[l] * sl[l] * sl[l] / sxx[l] : 0.0;
            gain += (g_l * g_l - q_l - charge) / (h_l + lam) +
                    (g_r * g_r - q_r - charge) / (h_r + lam) - ps[l];
            any = true;
        }
        if (bad || !any || !(gain > min_gain) || !(gain > gain_floor_ps)) {
            continue;
        }
        const double scored_gain = gain / denom;
        if (scored_gain > min_gain && (!cand.valid || scored_gain > cand.gain)) {
            cand.valid = true;
            cand.gain = scored_gain;
            cand.kind = job.kind;
            cand.prior_id = job.prior_id;
            cand.prior_value = job.prior_value;
            cand.bin_idx = static_cast<std::uint8_t>(b);
            cand.threshold = borders[b];
        }
    }
    if (cand.valid) {
        cand.proj = proj;
    }
    return cand;
}

CtrSplitCandidate score_ctr_job_trend(const HistBin* hist_f, std::size_t stride, std::uint16_t nb,
                                      const float* borders, std::size_t n_leaves,
                                      const double* leaf_h, const std::int32_t* leaf_c,
                                      const double* eb_v, bool ug, double lam, double min_h,
                                      std::int32_t min_c, double min_gain, double denom,
                                      const CtrScoreJob& job, const CtrProjection& proj) {
    CtrSplitCandidate cand;
    if (nb == 0U || stride != static_cast<std::size_t>(nb) + 1U) {
        return cand;
    }
    // Bin positions: bin b holds the values in (borders[b - 1], borders[b]]. Only the spacing
    // matters (the fit is invariant to an affine map of x).
    std::array<double, 256> xb{};
    for (std::size_t b = 0; b < stride; ++b) {
        if (nb == 1U) {
            xb[b] = static_cast<double>(b);
        } else if (b == 0U) {
            const double b0 = borders[0];
            xb[b] = b0 - 0.5 * (static_cast<double>(borders[1]) - b0);
        } else if (b == nb) {
            const double bl = borders[nb - 1U];
            xb[b] = bl + 0.5 * (bl - static_cast<double>(borders[nb - 2U]));
        } else {
            xb[b] = 0.5 * (static_cast<double>(borders[b - 1U]) + static_cast<double>(borders[b]));
        }
    }
    LeafBuf<double> m(leaf_buf_n(n_leaves));
    LeafBuf<double> beta(leaf_buf_n(n_leaves));
    LeafBuf<double> xbar(leaf_buf_n(n_leaves));
    LeafBuf<double> sxx(leaf_buf_n(n_leaves));
    const double tau2 = ebcat_tau2_trend(hist_f, n_leaves, stride, stride, leaf_c, xb.data(), eb_v,
                                         m, beta, xbar, sxx);
    if (exp_fast::cfg().ctrfast) {
        // Cache shrunk_g and post_var once per (l, b) so the parent sum and scan loop never
        // recompute ebcat_shrunk_g / ebcat_post_var (exact math, zero approximation).
        thread_local std::vector<double> tls_sg, tls_pv;
        const std::size_t cells = n_leaves * stride;
        tls_sg.resize(cells);
        tls_pv.resize(cells);
        LeafBuf<double> lg(leaf_buf_n(n_leaves));
        LeafBuf<double> lq(leaf_buf_n(n_leaves));
        LeafBuf<double> ps(leaf_buf_n(n_leaves));
        double ps_abs = 0.0;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            lg[l] = 0.0;
            lq[l] = 0.0;
            ps[l] = 0.0;
            if (leaf_c[l] <= 0) {
                continue;
            }
            const double vl = eb_v[l];
            const bool pos_v = vl > 0.0;
            const double ml = m[l];
            const double bl = beta[l];
            const double xl = xbar[l];
            const HistBin* hp = hist_f + l * stride;
            double* sgp = tls_sg.data() + l * stride;
            double* pvp = tls_pv.data() + l * stride;
            double gl_tot = 0.0;
            double ql_tot = 0.0;
            for (std::size_t b = 0; b < stride; ++b) {
                const HistBin& hb = hp[b];
                if (hb.c > 0) {
                    const double sv =
                        pos_v ? ebcat_shrunk_g(hb.g, hb.h, ml + bl * (xb[b] - xl), tau2, vl) : hb.g;
                    const double pv = (ug && pos_v) ? ebcat_post_var(hb.h, tau2, vl) : 0.0;
                    sgp[b] = sv;
                    pvp[b] = pv;
                    gl_tot += sv;
                    ql_tot -= pv;
                } else {
                    sgp[b] = 0.0;
                    pvp[b] = 0.0;
                }
            }
            lg[l] = gl_tot;
            lq[l] = ql_tot;
            if ((leaf_h[l] + lam) > 0.0) {
                ps[l] = (gl_tot * gl_tot - ql_tot) / (leaf_h[l] + lam);
            }
            ps_abs += std::fabs(ps[l]);
        }
        LeafBuf<double> gl(leaf_buf_n(n_leaves));
        LeafBuf<double> hl(leaf_buf_n(n_leaves));
        LeafBuf<double> ql(leaf_buf_n(n_leaves));
        LeafBuf<double> sl(leaf_buf_n(n_leaves));
        LeafBuf<std::int32_t> cl(leaf_buf_n(n_leaves));
        std::memset(gl.data(), 0, n_leaves * sizeof(double));
        std::memset(hl.data(), 0, n_leaves * sizeof(double));
        std::memset(ql.data(), 0, n_leaves * sizeof(double));
        std::memset(sl.data(), 0, n_leaves * sizeof(double));
        std::memset(cl.data(), 0, n_leaves * sizeof(std::int32_t));
        const double gain_floor_ps = 1e-12 * ps_abs;
        for (std::uint16_t b = 0U; b < nb; ++b) {
            const double xbb = xb[b];
            double gain = 0.0;
            bool any = false;
            bool bad = false;
            for (std::size_t l = 0; l < n_leaves; ++l) {
                const HistBin& hb = hist_f[l * stride + b];
                if (leaf_c[l] > 0 && hb.c > 0) {
                    gl[l] += tls_sg[l * stride + b];
                    if (ug) {
                        ql[l] -= tls_pv[l * stride + b];
                    }
                    if (hb.h > 0.0) {
                        sl[l] += hb.h * (xbb - xbar[l]);
                    }
                }
                hl[l] += hb.h;
                cl[l] += hb.c;
                if (bad) {
                    continue;
                }
                const std::int32_t c_l = cl[l];
                const std::int32_t c_r = leaf_c[l] - c_l;
                if (c_l <= 0 || c_r <= 0) {
                    continue;
                }
                if (c_l < min_c || c_r < min_c) {
                    bad = true;
                    continue;
                }
                const double h_l = hl[l];
                const double h_r = leaf_h[l] - h_l;
                if (h_l < min_h || h_r < min_h) {
                    if (h_l <= 0.0 || h_r <= 1e-12 * leaf_h[l]) {
                        continue;
                    }
                    bad = true;
                    continue;
                }
                const double g_l = gl[l];
                const double g_r = lg[l] - g_l;
                const double q_l = ql[l];
                const double q_r = lq[l] - q_l;
                const double charge =
                    (sxx[l] > 0.0 && eb_v[l] > 0.0) ? eb_v[l] * sl[l] * sl[l] / sxx[l] : 0.0;
                gain += (g_l * g_l - q_l - charge) / (h_l + lam) +
                        (g_r * g_r - q_r - charge) / (h_r + lam) - ps[l];
                any = true;
            }
            if (bad || !any || !(gain > min_gain) || !(gain > gain_floor_ps)) {
                continue;
            }
            const double scored_gain = gain / denom;
            if (scored_gain > min_gain && (!cand.valid || scored_gain > cand.gain)) {
                cand.valid = true;
                cand.gain = scored_gain;
                cand.kind = job.kind;
                cand.prior_id = job.prior_id;
                cand.prior_value = job.prior_value;
                cand.bin_idx = static_cast<std::uint8_t>(b);
                cand.threshold = borders[b];
            }
        }
        if (cand.valid) {
            cand.proj = proj;
        }
        return cand;
    }
    // A leaf without a positive noise variance keeps its sums (no shrinkage, no charge).
    const auto shrunk = [&](std::size_t l, std::size_t b, const HistBin& hb) {
        return (eb_v[l] > 0.0)
                   ? ebcat_shrunk_g(hb.g, hb.h, m[l] + beta[l] * (xb[b] - xbar[l]), tau2, eb_v[l])
                   : hb.g;
    };
    // Parents: shrunken totals and (with UGAIN) minus their posterior variance.
    LeafBuf<double> lg(leaf_buf_n(n_leaves));
    LeafBuf<double> lq(leaf_buf_n(n_leaves));
    LeafBuf<double> ps(leaf_buf_n(n_leaves));
    double ps_abs = 0.0;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        lg[l] = 0.0;
        lq[l] = 0.0;
        ps[l] = 0.0;
        if (leaf_c[l] <= 0) {
            continue;
        }
        for (std::size_t b = 0; b < stride; ++b) {
            const HistBin& hb = hist_f[l * stride + b];
            if (hb.c > 0) {
                lg[l] += shrunk(l, b, hb);
                if (ug) {
                    lq[l] -= ebcat_post_var(hb.h, tau2, eb_v[l]);
                }
            }
        }
        if ((leaf_h[l] + lam) > 0.0) {
            ps[l] = (lg[l] * lg[l] - lq[l]) / (leaf_h[l] + lam);
        }
        ps_abs += std::fabs(ps[l]);
    }
    LeafBuf<double> gl(leaf_buf_n(n_leaves));
    LeafBuf<double> hl(leaf_buf_n(n_leaves));
    LeafBuf<double> ql(leaf_buf_n(n_leaves));
    LeafBuf<double> sl(leaf_buf_n(n_leaves));
    LeafBuf<std::int32_t> cl(leaf_buf_n(n_leaves));
    for (std::uint16_t b = 0U; b < nb; ++b) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            const HistBin& hb = hist_f[l * stride + b];
            if (leaf_c[l] > 0 && hb.c > 0) {
                gl[l] += shrunk(l, b, hb);
                if (ug) {
                    ql[l] -= ebcat_post_var(hb.h, tau2, eb_v[l]);
                }
                if (hb.h > 0.0) {
                    sl[l] += hb.h * (xb[b] - xbar[l]);
                }
            }
            hl[l] += hb.h;
            cl[l] += hb.c;
        }
        // As eval_multi_leaf_gain_ug (no pooled noise), plus the slope charge on both children.
        double gain = 0.0;
        bool any = false;
        bool bad = false;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            const std::int32_t c_l = cl[l];
            const std::int32_t c_r = leaf_c[l] - c_l;
            if (c_l <= 0 || c_r <= 0) {
                continue;
            }
            if (c_l < min_c || c_r < min_c) {
                bad = true;
                break;
            }
            const double h_l = hl[l];
            const double h_r = leaf_h[l] - h_l;
            if (h_l < min_h || h_r < min_h) {
                if (h_l <= 0.0 || h_r <= 1e-12 * leaf_h[l]) {
                    continue;
                }
                bad = true;
                break;
            }
            const double g_l = gl[l];
            const double g_r = lg[l] - g_l;
            const double q_l = ql[l];
            const double q_r = lq[l] - q_l;
            const double charge =
                (sxx[l] > 0.0 && eb_v[l] > 0.0) ? eb_v[l] * sl[l] * sl[l] / sxx[l] : 0.0;
            gain += (g_l * g_l - q_l - charge) / (h_l + lam) +
                    (g_r * g_r - q_r - charge) / (h_r + lam) - ps[l];
            any = true;
        }
        if (bad || !any || !(gain > min_gain) || !(gain > 1e-12 * ps_abs)) {
            continue;
        }
        const double scored_gain = gain / denom;
        if (scored_gain > min_gain && (!cand.valid || scored_gain > cand.gain)) {
            cand.valid = true;
            cand.gain = scored_gain;
            cand.kind = job.kind;
            cand.prior_id = job.prior_id;
            cand.prior_value = job.prior_value;
            cand.bin_idx = static_cast<std::uint8_t>(b);
            cand.threshold = borders[b];
        }
    }
    if (cand.valid) {
        cand.proj = proj;
    }
    return cand;
}

void compute_ctr_miss_group(const Dataset& ds, const CtrProjection& proj,
                            std::span<const std::uint32_t> perm, const CtrGrowContext& ctr_ctx,
                            const Params& params, CtrMissGroup& mg, CtrThreadScratch& ts) {
    const std::size_t n = ds.n_rows();
    compute_projection_hashes(ds, proj, ts.proj_hashes.data());
    if (mg.need_tm) {
        constexpr std::array<double, 3> kUnitPriors = {0.0, 0.5, 1.0};
        const double reg_prior = ctr_ctx.prior;
        const std::span<const double> prior_span = ctr_ctx.is_unit_target
                                                       ? std::span<const double>(kUnitPriors)
                                                       : std::span<const double>(&reg_prior, 1U);
        const std::size_t n_uniq = compute_online_ctr_multi_prior(
            ts.proj_hashes.data(), n, perm, ctr_ctx.target_y, ctr_ctx.sample_weight, prior_span,
            params.ctr_prior_weight, ts.scratch, ts.ctr_vals.data(), ctr_ctx.state->excl_group,
            &ts.grp_scratch);
        mg.tm_cols.resize(prior_span.size());
        for (std::size_t p_idx = 0U; p_idx < prior_span.size(); ++p_idx) {
            CtrCachedCol& col = mg.tm_cols[p_idx];
            col.bins.resize(n);
            col.n_unique_keys = n_uniq;
            const float* src_vals = ts.ctr_vals.data() + p_idx * n;
            if (ctr_ctx.is_unit_target) {
                (void)build_uniform_unit_borders_and_bins(src_vals, n, params.ctr_max_borders,
                                                          col.borders, col.bins.data());
            } else {
                (void)build_ctr_borders_and_bins(src_vals, nullptr, n, true, params.ctr_max_borders,
                                                 ts.sample_vals, col.borders, col.bins.data());
            }
        }
    }
    if (mg.need_cnt) {
        const std::size_t n_uniq =
            compute_online_counter(ts.proj_hashes.data(), n, ts.scratch, ts.ctr_vals.data());
        mg.cnt_col.bins.resize(n);
        mg.cnt_col.n_unique_keys = n_uniq;
        (void)build_uniform_unit_borders_and_bins(ts.ctr_vals.data(), n, params.ctr_max_borders,
                                                  mg.cnt_col.borders, mg.cnt_col.bins.data());
    }
}

} // namespace

void add_unique_ctr_proj(std::vector<CtrProjection>& used, const CtrProjection& proj) {
    for (const auto& existing : used) {
        if (existing == proj) {
            return;
        }
    }
    used.push_back(proj);
}

// 4 on every architecture: 8 spills on x86-64 (16 registers; GCC 14, MSVC) and, although it stays
// in registers on AArch64, was 15-18% slower on Linux ARM in CI (more bins in flight per row).
#ifndef MITER_CTR_GROUP
#define MITER_CTR_GROUP 4
#endif

/// One pass over the rows filling NG histograms; NG is a constant so the pointers and strides stay
/// in registers. Each bin adds its rows in increasing t, as one pass per histogram would.
template <std::size_t NG>
inline void fill_ctr_hists(std::size_t n_root, bool is_contiguous, const std::uint32_t* rows,
                           const LeafId* leaf_ids, const float* g_seq, const float* h_seq,
                           const std::uint8_t* const* bins_in, const std::size_t* strides_in,
                           HistBin* const* hists_in) noexcept {
    const std::uint8_t* bins[NG];
    std::size_t strides[NG];
    HistBin* hists[NG];
    for (std::size_t k = 0; k < NG; ++k) {
        bins[k] = bins_in[k];
        strides[k] = strides_in[k];
        hists[k] = hists_in[k];
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : rows[t];
        const std::size_t leaf = leaf_ids[t];
        const double gv = static_cast<double>(g_seq[t]);
        const double hv = static_cast<double>(h_seq[t]);
        for (std::size_t k = 0; k < NG; ++k) {
            HistBin& hb = hists[k][leaf * strides[k] + bins[k][r]];
            hb.g += gv;
            hb.h += hv;
            hb.c += 1;
        }
    }
}

/// As fill_ctr_hists over the small children's rows (collect_small_pair_rows): histogram index is
/// the pair, not the leaf. NG = 0 takes the count at run time.
template <std::size_t NG>
inline void fill_ctr_hists_small(std::size_t n_small, const std::uint32_t* s_rows,
                                 const LeafId* s_pairs, const float* s_g, const float* s_h,
                                 std::size_t ng_rt, const std::uint8_t* const* bins_in,
                                 const std::size_t* strides_in, HistBin* const* hists_in) noexcept {
    constexpr std::size_t kMax = (NG > 0U) ? NG : MITER_CTR_GROUP;
    const std::size_t ng = (NG > 0U) ? NG : ng_rt;
    const std::uint8_t* bins[kMax];
    std::size_t strides[kMax];
    HistBin* hists[kMax];
    for (std::size_t k = 0; k < ng; ++k) {
        bins[k] = bins_in[k];
        strides[k] = strides_in[k];
        hists[k] = hists_in[k];
    }
    for (std::size_t s = 0; s < n_small; ++s) {
        const std::size_t r = s_rows[s];
        const std::size_t pr = s_pairs[s];
        const double gv = static_cast<double>(s_g[s]);
        const double hv = static_cast<double>(s_h[s]);
        for (std::size_t k = 0; k < ng; ++k) {
            HistBin& hb = hists[k][pr * strides[k] + bins[k][r]];
            hb.g += gv;
            hb.h += hv;
            hb.c += 1;
        }
    }
}

/// As fill_ctr_hists using 12-byte HistBinF32 (float g, float h, int32 c) for L1-friendly CTR.
template <std::size_t NG>
inline void fill_ctr_hists_f32(std::size_t n_root, bool is_contiguous, const std::uint32_t* rows,
                               const LeafId* leaf_ids, const float* g_seq, const float* h_seq,
                               const std::uint8_t* const* bins_in, const std::size_t* strides_in,
                               SymmetricWorkspace::HistBinF32* const* hists_in) noexcept {
    const std::uint8_t* bins[NG];
    std::size_t strides[NG];
    SymmetricWorkspace::HistBinF32* hists[NG];
    for (std::size_t k = 0; k < NG; ++k) {
        bins[k] = bins_in[k];
        strides[k] = strides_in[k];
        hists[k] = hists_in[k];
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : rows[t];
        const std::size_t leaf = leaf_ids[t];
        const float gv = g_seq[t];
        const float hv = h_seq[t];
        for (std::size_t k = 0; k < NG; ++k) {
            SymmetricWorkspace::HistBinF32& hb = hists[k][leaf * strides[k] + bins[k][r]];
            hb.g += gv;
            hb.h += hv;
            hb.c += 1;
        }
    }
}

template <std::size_t NG>
inline void fill_ctr_hists_small_f32(std::size_t n_small, const std::uint32_t* s_rows,
                                     const LeafId* s_pairs, const float* s_g, const float* s_h,
                                     std::size_t ng_rt, const std::uint8_t* const* bins_in,
                                     const std::size_t* strides_in,
                                     SymmetricWorkspace::HistBinF32* const* hists_in) noexcept {
    constexpr std::size_t kMax = (NG > 0U) ? NG : MITER_CTR_GROUP;
    const std::size_t ng = (NG > 0U) ? NG : ng_rt;
    const std::uint8_t* bins[kMax];
    std::size_t strides[kMax];
    SymmetricWorkspace::HistBinF32* hists[kMax];
    for (std::size_t k = 0; k < ng; ++k) {
        bins[k] = bins_in[k];
        strides[k] = strides_in[k];
        hists[k] = hists_in[k];
    }
    for (std::size_t s = 0; s < n_small; ++s) {
        const std::size_t r = s_rows[s];
        const std::size_t pr = s_pairs[s];
        const float gv = s_g[s];
        const float hv = s_h[s];
        for (std::size_t k = 0; k < ng; ++k) {
            SymmetricWorkspace::HistBinF32& hb = hists[k][pr * strides[k] + bins[k][r]];
            hb.g += gv;
            hb.h += hv;
            hb.c += 1;
        }
    }
}

inline void reconstruct_sym_hist_from_small_f32(SymmetricWorkspace::HistBinF32* hist_f,
                                                const SymmetricWorkspace::HistBinF32* prev_f,
                                                const std::uint8_t* small_bit, std::size_t n_pairs,
                                                std::size_t stride) noexcept {
    for (std::size_t p = n_pairs; p > 0U; --p) {
        const std::size_t pp = p - 1U;
        const std::size_t sb = small_bit[pp];
        const std::size_t small_l = 2U * pp + sb;
        const std::size_t large_l = 2U * pp + (1U - sb);
        const SymmetricWorkspace::HistBinF32* src_small = hist_f + pp * stride;
        const SymmetricWorkspace::HistBinF32* __restrict src_prev = prev_f + pp * stride;
        SymmetricWorkspace::HistBinF32* dst_small = hist_f + small_l * stride;
        SymmetricWorkspace::HistBinF32* dst_large = hist_f + large_l * stride;
        for (std::size_t b = 0U; b < stride; ++b) {
            const SymmetricWorkspace::HistBinF32 sh = src_small[b];
            const SymmetricWorkspace::HistBinF32 ph = src_prev[b];
            dst_small[b] = sh;
            dst_large[b] = SymmetricWorkspace::HistBinF32{ph.g - sh.g, ph.h - sh.h, ph.c - sh.c};
        }
    }
}

CtrSplitCandidate
find_sym_ctr_split(const Dataset& ds, const std::vector<std::uint32_t>& active_cat,
                   const std::vector<CtrProjection>& used_projs, const LeafId* leaf_ids,
                   const std::uint32_t* rows, std::size_t n_root, bool is_contiguous,
                   std::size_t n_leaves, const float* g_seq, const float* h_seq,
                   const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
                   const double* parent_score, double lam, double min_h, std::int32_t min_c,
                   double min_gain, const Params& params, std::size_t tree_index, std::size_t depth,
                   std::size_t depth_limit, std::size_t n_small, const std::uint8_t* small_bit,
                   int n_threads, SymmetricWorkspace& sym, const CtrGrowContext& ctr_ctx) {
    CtrSplitCandidate best;
    sym.ctr_brd_j = 0U;
    sym.ctr_brd_k = 0U;
    CtrTrainingState& state = *ctr_ctx.state;
    // Histogram subtraction: the previous level of this tree kept its jobs' histograms, and the
    // small children's rows are collected. Invalidated here; set again below if this level keeps.
    const bool prev_ok = small_bit != nullptr && depth >= 1U && sym.ctr_prev_tree == tree_index &&
                         sym.ctr_prev_depth + 1U == depth;
    sym.ctr_prev_depth = static_cast<std::size_t>(-1);
    const std::size_t n = ds.n_rows();
    const int eff_max_cplx = state.effective_max_complexity;
    if (eff_max_cplx <= 0) {
        return best;
    }

    std::vector<CtrProjection> cand_projs;
    cand_projs.reserve(active_cat.size() * (used_projs.size() + 1U));
    const std::size_t min_card =
        std::max<std::size_t>(static_cast<std::size_t>(params.max_cat_to_onehot),
                              static_cast<std::size_t>(std::max(params.ctr_min_cardinality, 0)));
    for (const std::uint32_t f : active_cat) {
        const std::size_t cm = ds.cat_sub_index(f);
        if (state.cat_cardinalities[cm] > min_card) {
            cand_projs.push_back(CtrProjection{{f}});
        }
    }
    if (depth >= 1U && eff_max_cplx >= 2) {
        const auto max_cplx = static_cast<std::size_t>(
            (exp_fast::cfg().ctr3 && n >= 2000U) ? std::max(eff_max_cplx, 3) : eff_max_cplx);
        // Combination partners: every active categorical feature, or the ctr_max_combo_partners
        // with the most split gain so far (an unbounded search costs as many CTR columns as
        // projections x features: 600+ per level on 60 categorical features).
        std::vector<std::uint32_t> partners(active_cat.begin(), active_cat.end());
        auto max_partners = static_cast<std::size_t>(std::max(params.ctr_max_combo_partners, 0));
        if (exp_fast::cfg().ctrcombo && max_partners > 0U) {
            max_partners = std::max<std::size_t>(max_partners, 12U);
        }
        if (max_partners > 0U && partners.size() > max_partners) {
            const auto& gain = state.cat_split_gain;
            const auto rank = [&](std::uint32_t a, std::uint32_t b) {
                const double ga = a < gain.size() ? gain[a] : 0.0;
                const double gb = b < gain.size() ? gain[b] : 0.0;
                if (ga != gb) {
                    return ga > gb;
                }
                const std::size_t ca = state.cat_cardinalities[ds.cat_sub_index(a)];
                const std::size_t cb = state.cat_cardinalities[ds.cat_sub_index(b)];
                if (ca != cb) {
                    return ca > cb;
                }
                return a < b;
            };
            std::partial_sort(partners.begin(),
                              partners.begin() + static_cast<std::ptrdiff_t>(max_partners),
                              partners.end(), rank);
            partners.resize(max_partners);
        }
        for (const auto& base : used_projs) {
            if (base.complexity() >= max_cplx) {
                continue;
            }
            for (const std::uint32_t f : partners) {
                if (std::find(base.cat_features.begin(), base.cat_features.end(), f) !=
                    base.cat_features.end()) {
                    continue;
                }
                CtrProjection next = base;
                next.cat_features.push_back(f);
                std::sort(next.cat_features.begin(), next.cat_features.end());
                cand_projs.push_back(std::move(next));
            }
        }
    }
    std::sort(cand_projs.begin(), cand_projs.end());
    cand_projs.erase(std::unique(cand_projs.begin(), cand_projs.end()), cand_projs.end());
    if (cand_projs.empty()) {
        return best;
    }

    const std::size_t n_projs = cand_projs.size();
    const std::size_t perm_seq =
        ctr_ctx.perm_seq == CtrGrowContext::kPermSeqTree ? tree_index : ctr_ctx.perm_seq;
    const auto perm_idx = static_cast<std::uint32_t>(perm_seq % state.n_perms);
    const auto& perm = state.perms[perm_idx];
    const std::size_t n_priors = ctr_ctx.is_unit_target ? 3U : 1U;
    constexpr std::array<double, 3> kUnitPriors = {0.0, 0.5, 1.0};

    std::vector<std::array<const CtrCachedCol*, 3>> tm_ptrs(n_projs, {nullptr, nullptr, nullptr});
    std::vector<const CtrCachedCol*> cnt_ptrs(n_projs, nullptr);
    std::unordered_set<const CtrCachedCol*> pinned_cols;
    std::vector<CtrMissGroup> miss_groups;
    miss_groups.reserve(n_projs);

    for (std::size_t pi = 0U; pi < n_projs; ++pi) {
        bool need_tm = false;
        for (std::size_t p_idx = 0U; p_idx < n_priors; ++p_idx) {
            CtrCacheKey key{cand_projs[pi], CtrKind::TargetMean, ctr_ctx.target_id, perm_idx,
                            static_cast<std::uint8_t>(p_idx)};
            if (const auto it = state.cache.find(key); it != state.cache.end()) {
                tm_ptrs[pi][p_idx] = &it->second;
                pinned_cols.insert(&it->second);
            } else {
                need_tm = true;
            }
        }
        bool need_cnt = false;
        CtrCacheKey cnt_key{cand_projs[pi], CtrKind::Counter, 0U, 0U, 0U};
        if (const auto it = state.cache.find(cnt_key); it != state.cache.end()) {
            cnt_ptrs[pi] = &it->second;
            pinned_cols.insert(&it->second);
        } else {
            need_cnt = true;
        }
        if (need_tm || need_cnt) {
            CtrMissGroup mg;
            mg.proj_idx = pi;
            mg.need_tm = need_tm;
            mg.need_cnt = need_cnt;
            miss_groups.push_back(std::move(mg));
        }
    }

    auto cache_insert_with_evict = [&](CtrCacheKey&& key,
                                       CtrCachedCol&& col) -> const CtrCachedCol* {
        const std::size_t bytes = col.byte_size();
        if (bytes > kMaxCtrCacheBytes) {
            return nullptr;
        }
        // FIFO eviction of entries not pinned by this level.
        std::size_t scanned = 0U;
        const std::size_t max_scan = state.cache_order.size();
        while (state.cache_bytes + bytes > kMaxCtrCacheBytes && !state.cache_order.empty() &&
               scanned < max_scan) {
            CtrCacheKey oldest = std::move(state.cache_order.front());
            state.cache_order.pop_front();
            ++scanned;
            const auto it = state.cache.find(oldest);
            if (it == state.cache.end()) {
                continue;
            }
            if (pinned_cols.find(&it->second) != pinned_cols.end()) {
                state.cache_order.push_back(std::move(oldest));
                continue;
            }
            const std::size_t ev_bytes = it->second.byte_size();
            state.cache_bytes =
                (state.cache_bytes >= ev_bytes) ? (state.cache_bytes - ev_bytes) : 0U;
            state.cache.erase(it);
        }
        if (state.cache_bytes + bytes > kMaxCtrCacheBytes) {
            return nullptr;
        }
        state.cache_bytes += bytes;
        CtrCacheKey order_key = key;
        auto [it, inserted] = state.cache.emplace(std::move(key), std::move(col));
        if (inserted) {
            state.cache_order.push_back(std::move(order_key));
        }
        pinned_cols.insert(&it->second);
        return &it->second;
    };

    if (!miss_groups.empty()) {
        const int ctr_threads =
            std::min(n_threads, static_cast<int>(state.thread_scratches.size()));
        if (ctr_threads > 1 && miss_groups.size() >= 2U) {
            std::exception_ptr first_exc;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(ctr_threads)
#endif
            for (std::ptrdiff_t mi = 0; mi < static_cast<std::ptrdiff_t>(miss_groups.size());
                 ++mi) {
                try {
#ifdef _OPENMP
                    const auto tid = static_cast<std::size_t>(omp_get_thread_num());
#else
                    const std::size_t tid = 0U;
#endif
                    CtrMissGroup& mg = miss_groups[static_cast<std::size_t>(mi)];
                    compute_ctr_miss_group(ds, cand_projs[mg.proj_idx], perm, ctr_ctx, params, mg,
                                           state.thread_scratches[tid]);
                } catch (...) {
#ifdef _OPENMP
#pragma omp critical
#endif
                    if (!first_exc) {
                        first_exc = std::current_exception();
                    }
                }
            }
            if (first_exc) {
                std::rethrow_exception(first_exc);
            }
        } else {
            for (CtrMissGroup& mg : miss_groups) {
                compute_ctr_miss_group(ds, cand_projs[mg.proj_idx], perm, ctr_ctx, params, mg,
                                       state.thread_scratches[0]);
            }
        }

        for (CtrMissGroup& mg : miss_groups) {
            const std::size_t pi = mg.proj_idx;
            if (mg.need_tm) {
                for (std::size_t p_idx = 0U; p_idx < mg.tm_cols.size(); ++p_idx) {
                    if (tm_ptrs[pi][p_idx] != nullptr) {
                        continue;
                    }
                    CtrCacheKey key{cand_projs[pi], CtrKind::TargetMean, ctr_ctx.target_id,
                                    perm_idx, static_cast<std::uint8_t>(p_idx)};
                    const CtrCachedCol* cached =
                        cache_insert_with_evict(std::move(key), std::move(mg.tm_cols[p_idx]));
                    tm_ptrs[pi][p_idx] = (cached != nullptr) ? cached : &mg.tm_cols[p_idx];
                }
            }
            if (mg.need_cnt && cnt_ptrs[pi] == nullptr) {
                CtrCacheKey cnt_key{cand_projs[pi], CtrKind::Counter, 0U, 0U, 0U};
                const CtrCachedCol* cached =
                    cache_insert_with_evict(std::move(cnt_key), std::move(mg.cnt_col));
                cnt_ptrs[pi] = (cached != nullptr) ? cached : &mg.cnt_col;
            }
        }
    }

    std::vector<CtrScoreJob> jobs;
    jobs.reserve(n_projs * (n_priors + 1U));
    for (std::size_t pi = 0U; pi < n_projs; ++pi) {
        for (std::size_t p_idx = 0U; p_idx < n_priors; ++p_idx) {
            const CtrCachedCol* col = tm_ptrs[pi][p_idx];
            if (col != nullptr && !col->borders.empty()) {
                const double p_val = ctr_ctx.is_unit_target ? kUnitPriors[p_idx] : ctr_ctx.prior;
                jobs.push_back(CtrScoreJob{pi, CtrKind::TargetMean,
                                           static_cast<std::uint8_t>(p_idx), p_val, col});
            }
        }
        const CtrCachedCol* c_col = cnt_ptrs[pi];
        if (c_col != nullptr && !c_col->borders.empty() && c_col->n_unique_keys > 1U) {
            jobs.push_back(CtrScoreJob{pi, CtrKind::Counter, 0U, 0.0, c_col});
        }
    }
    if (jobs.empty()) {
        return best;
    }

    const std::size_t min_rep = (n >= 40U) ? std::max<std::size_t>(20U, n / 20U) : (n / 2U);
    auto skipped = [&](const CtrScoreJob& job) noexcept {
        const std::size_t cplx = cand_projs[job.proj_idx].complexity();
        const std::size_t n_uniq = job.col->n_unique_keys;
        const std::size_t n_rep = (n > n_uniq) ? (n - n_uniq) : 0U;
        return n_uniq <= 1U || (cplx >= 2U && n_rep < min_rep) ||
               (cplx == 1U && n >= 100U && n_rep < min_rep);
    };

    // Histograms of up to kGroup jobs are built in one pass over the rows: the row's leaf, g and h
    // are read once, and the jobs' independent sums overlap. Every bin still adds its rows in
    // increasing t, so the sums, and the models, are bit-identical to one pass per job.
    constexpr std::size_t kGroup = MITER_CTR_GROUP;
    const std::size_t hist_cap = sym.max_level_leaves * 256U;
    std::vector<std::size_t> live;
    live.reserve(jobs.size());
    for (std::size_t ji = 0U; ji < jobs.size(); ++ji) {
        if (!skipped(jobs[ji])) {
            live.push_back(ji);
        }
    }
    // Previous level's histogram of each job (same projection, kind, prior and bins: the CTR
    // column is fixed within a tree, since the permutation is fixed per tree). Jobs with one
    // are built from the small children only, the large = parent - small. Jobs are grouped apart.
    const std::size_t n_pairs = n_leaves / 2U;
    const bool use_f32_ctr = exp_fast::cfg().ctrfast2 && !(sym.brd_vref >= 1e25);
    const bool prev_ok_f32 = prev_ok && sym.ctr_prev_f32_valid;
    const bool prev_ok_f64 = prev_ok && !sym.ctr_prev_f32_valid;
    sym.ctr_prev_f32_valid = false;
    std::vector<const HistBin*> prev_of(jobs.size(), nullptr);
    std::vector<const SymmetricWorkspace::HistBinF32*> prev_of_f32(jobs.size(), nullptr);
    if (use_f32_ctr ? prev_ok_f32 : prev_ok_f64) {
        for (const std::size_t ji : live) {
            const CtrScoreJob& job = jobs[ji];
            const std::size_t stride = job.col->borders.size() + 1U;
            auto match = [&](const SymmetricWorkspace::CtrLevelHist& e) noexcept {
                const bool ok_buf =
                    use_f32_ctr ? (e.f32_len == n_pairs * stride)
                                : (!e.hist.empty() && e.hist.size() == n_pairs * stride);
                return ok_buf && e.kind == job.kind && e.prior_id == job.prior_id &&
                       e.stride == stride && e.proj == cand_projs[job.proj_idx];
            };
            const SymmetricWorkspace::CtrLevelHist* found = nullptr;
            if (ji < sym.ctr_prev.size() && match(sym.ctr_prev[ji])) {
                found = &sym.ctr_prev[ji];
            } else {
                for (const auto& e : sym.ctr_prev) {
                    if (match(e)) {
                        found = &e;
                        break;
                    }
                }
            }
            if (found != nullptr) {
                if (use_f32_ctr) {
                    prev_of_f32[ji] = sym.ctr_prev_f32_buf.data() + found->f32_off;
                } else {
                    prev_of[ji] = found->hist.data();
                }
            }
        }
    }
    // Jobs without a previous histogram first, then those with one, each in job order.
    const std::size_t n_live_full = static_cast<std::size_t>(std::stable_partition(
        live.begin(), live.end(),
        [&](std::size_t ji) noexcept {
            return use_f32_ctr ? (prev_of_f32[ji] == nullptr) : (prev_of[ji] == nullptr);
        }) - live.begin());
    // This level's histograms are kept for the next one if they fit the budget.
    constexpr std::size_t kCtrKeepBytes = std::size_t{128} << 20U;
    bool keep = depth + 1U < depth_limit;
    std::size_t total_f32_bins = 0U;
    if (keep) {
        std::size_t bytes = 0U;
        for (const std::size_t ji : live) {
            const std::size_t nbins = n_leaves * (jobs[ji].col->borders.size() + 1U);
            total_f32_bins += nbins;
            bytes += nbins * (use_f32_ctr ? sizeof(SymmetricWorkspace::HistBinF32)
                                          : sizeof(HistBin));
        }
        keep = bytes <= kCtrKeepBytes;
    }
    if (keep) {
        sym.ctr_cur.resize(jobs.size());
        for (std::size_t ji = 0U; ji < jobs.size(); ++ji) {
            auto& e = sym.ctr_cur[ji];
            e.proj = cand_projs[jobs[ji].proj_idx];
            e.kind = jobs[ji].kind;
            e.prior_id = jobs[ji].prior_id;
            e.stride = jobs[ji].col->borders.size() + 1U;
            e.f32_off = 0U;
            e.f32_len = 0U;
            if (use_f32_ctr) {
                e.hist.clear();
            } else {
                e.hist.clear();
            }
        }
        if (use_f32_ctr) {
            sym.ctr_cur_f32_buf.resize(total_f32_bins);
            std::size_t off = 0U;
            for (const std::size_t ji : live) {
                const std::size_t nbins = n_leaves * (jobs[ji].col->borders.size() + 1U);
                sym.ctr_cur[ji].f32_off = off;
                sym.ctr_cur[ji].f32_len = nbins;
                off += nbins;
            }
        }
    }

    // With several threads, groups are made small enough that every thread gets work (the old
    // code split single jobs across threads; one group of 8 would run on one thread).
    std::size_t group = kGroup;
    if (n_threads > 1) {
        const std::size_t per_thread = (live.size() + static_cast<std::size_t>(n_threads) - 1U) /
                                       static_cast<std::size_t>(n_threads);
        group = std::clamp<std::size_t>(per_thread, 1U, kGroup);
    }
    const std::size_t n_groups_full = (n_live_full + group - 1U) / group;
    const std::size_t n_live_sub = live.size() - n_live_full;
    const std::size_t n_groups = n_groups_full + (n_live_sub + group - 1U) / group;
    const int group_threads = (n_threads > 1 && n_groups >= 2U) ? n_threads : 1;
    std::size_t max_stride_f32 = 1U;
    if (use_f32_ctr) {
        for (const std::size_t ji : live) {
            max_stride_f32 = std::max(max_stride_f32, jobs[ji].col->borders.size() + 1U);
        }
        const std::size_t hist_cap_f32 = sym.max_level_leaves * max_stride_f32;
        const std::size_t need_f32 = static_cast<std::size_t>(group_threads) * kGroup * hist_cap_f32;
        if (sym.ctr_group_hists_f32.size() < need_f32) {
            sym.ctr_group_hists_f32.resize(need_f32);
        }
    } else {
        const std::size_t need = static_cast<std::size_t>(group_threads) * kGroup * hist_cap;
        if (sym.ctr_group_hists.size() < need) {
            sym.ctr_group_hists.resize(need);
        }
    }
    const std::size_t hist_cap_f32 = sym.max_level_leaves * max_stride_f32;

    std::vector<CtrSplitCandidate> job_results(jobs.size());
    auto score_group = [&](std::size_t gi, std::size_t tid) {
        const bool sub = gi >= n_groups_full;
        const std::size_t j0 = sub ? n_live_full + (gi - n_groups_full) * group : gi * group;
        const std::size_t j_end = sub ? live.size() : n_live_full;
        const std::size_t ng = std::min(group, j_end - j0);
        HistBin* hists[kGroup] = {};
        SymmetricWorkspace::HistBinF32* hists_f32[kGroup] = {};
        const std::uint8_t* bins[kGroup] = {};
        std::size_t strides[kGroup] = {};
        for (std::size_t k = 0; k < ng; ++k) {
            const CtrCachedCol& col = *jobs[live[j0 + k]].col;
            strides[k] = col.borders.size() + 1U;
            bins[k] = col.bins.data();
            if (use_f32_ctr) {
                hists_f32[k] = sym.ctr_group_hists_f32.data() + (tid * kGroup + k) * hist_cap_f32;
                std::fill_n(hists_f32[k], (sub ? n_pairs : n_leaves) * strides[k],
                            SymmetricWorkspace::HistBinF32{});
            } else {
                hists[k] = sym.ctr_group_hists.data() + (tid * kGroup + k) * hist_cap;
                std::fill_n(hists[k], (sub ? n_pairs : n_leaves) * strides[k], HistBin{});
            }
        }
        if (use_f32_ctr) {
            if (sub) {
                const std::uint32_t* s_rows = sym.small_rows.data();
                const LeafId* s_pairs = sym.small_pairs.data();
                if (ng == kGroup) {
                    fill_ctr_hists_small_f32<kGroup>(n_small, s_rows, s_pairs, sym.small_g.data(),
                                                     sym.small_h.data(), ng, bins, strides,
                                                     hists_f32);
                } else {
                    fill_ctr_hists_small_f32<0U>(n_small, s_rows, s_pairs, sym.small_g.data(),
                                                 sym.small_h.data(), ng, bins, strides, hists_f32);
                }
                for (std::size_t k = 0; k < ng; ++k) {
                    reconstruct_sym_hist_from_small_f32(hists_f32[k], prev_of_f32[live[j0 + k]],
                                                        small_bit, n_pairs, strides[k]);
                }
            } else if (ng == kGroup) {
                fill_ctr_hists_f32<kGroup>(n_root, is_contiguous, rows, leaf_ids, g_seq, h_seq,
                                           bins, strides, hists_f32);
            } else {
                for (std::size_t t = 0; t < n_root; ++t) {
                    const std::size_t r = is_contiguous ? t : rows[t];
                    const std::size_t leaf = leaf_ids[t];
                    const float gv = g_seq[t];
                    const float hv = h_seq[t];
                    for (std::size_t k = 0; k < ng; ++k) {
                        SymmetricWorkspace::HistBinF32& hb =
                            hists_f32[k][leaf * strides[k] + bins[k][r]];
                        hb.g += gv;
                        hb.h += hv;
                        hb.c += 1;
                    }
                }
            }
            if (keep) {
                for (std::size_t k = 0; k < ng; ++k) {
                    const auto& e = sym.ctr_cur[live[j0 + k]];
                    std::memcpy(sym.ctr_cur_f32_buf.data() + e.f32_off, hists_f32[k],
                                e.f32_len * sizeof(SymmetricWorkspace::HistBinF32));
                }
            }
        } else if (sub) {
            const std::uint32_t* s_rows = sym.small_rows.data();
            const LeafId* s_pairs = sym.small_pairs.data();
            if (ng == kGroup) {
                fill_ctr_hists_small<kGroup>(n_small, s_rows, s_pairs, sym.small_g.data(),
                                             sym.small_h.data(), ng, bins, strides, hists);
            } else {
                fill_ctr_hists_small<0U>(n_small, s_rows, s_pairs, sym.small_g.data(),
                                         sym.small_h.data(), ng, bins, strides, hists);
            }
            for (std::size_t k = 0; k < ng; ++k) {
                reconstruct_sym_hist_from_small(hists[k], prev_of[live[j0 + k]], small_bit, n_pairs,
                                                strides[k]);
            }
        } else if (ng == kGroup) {
            fill_ctr_hists<kGroup>(n_root, is_contiguous, rows, leaf_ids, g_seq, h_seq, bins,
                                   strides, hists);
        } else {
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::size_t r = is_contiguous ? t : rows[t];
                const std::size_t leaf = leaf_ids[t];
                const double gv = static_cast<double>(g_seq[t]);
                const double hv = static_cast<double>(h_seq[t]);
                for (std::size_t k = 0; k < ng; ++k) {
                    HistBin& hb = hists[k][leaf * strides[k] + bins[k][r]];
                    hb.g += gv;
                    hb.h += hv;
                    hb.c += 1;
                }
            }
        }
        if (keep && !use_f32_ctr) {
            for (std::size_t k = 0; k < ng; ++k) {
                sym.ctr_cur[live[j0 + k]].hist.assign(hists[k], hists[k] + n_leaves * strides[k]);
            }
        }
        // MITER_EXP_UGAIN: a Q histogram (.g = sum of g^2) per job, always from all rows (the
        // CTR jobs keep no previous-level Q histograms; G and H may come from subtraction).
        const bool ug = sym.ucfg.mode > 0;
        const UgNoise pq_lv = ug_noise_of(sym);
        const UgNoise* pq = (pq_lv.phi != nullptr) ? &pq_lv : nullptr;
        const double sh_r = (pq != nullptr) ? pq->sh_r : 0.0;
        const double sh_hc = (pq != nullptr) ? pq->sh_hcap : 0.0; // MITER_EXP_SMALLH
        const bool eb_ctr = sym.ebcat.ctr && sym.ebcat_v_cur >= 0.0;
        // MITER_EXP_BRD=ctrbrd (test_ctr_f7.py eval_ctr_candidate_brd): rows with a higher
        // TargetMean CTR expect a higher target, so a real effect left in g = score - y makes the
        // right (higher-CTR) side's mean gradient lower. The pooled contrast
        // sum_l w_l (mu_R - mu_L) / sum_l w_l, w_l = H_L H_R / (H_L + H_R), of the raw sums at the
        // job's chosen cut, over the leaves that can split (>= 2 min_c rows), must be negative;
        // >= 0 is the ordered CTR's bounce-back after earlier rounds fitted the target, not signal.
        // Whatever scored the cut (plain, UGAIN or EBCAT ctr / trend).
        const bool sign_gate = sym.brd.ctrbrd && ctr_ctx.sign_known;
        const auto bounced = [&](const CtrSplitCandidate& c, const HistBin* hist_f,
                                 std::size_t stride) {
            double sw = 0.0;
            double swd = 0.0;
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (leaf_c[l] < 2 * std::max(min_c, 1)) {
                    continue;
                }
                double gl = 0.0;
                double hl = 0.0;
                for (std::size_t b = 0; b <= c.bin_idx; ++b) {
                    gl += hist_f[l * stride + b].g;
                    hl += hist_f[l * stride + b].h;
                }
                const double hr = leaf_h[l] - hl;
                if (!(hl > 1e-12) || !(hr > 1e-12)) {
                    continue;
                }
                const double w = hl * hr / (hl + hr);
                sw += w;
                swd += w * ((leaf_g[l] - gl) / hr - gl / hl);
            }
            return !(sw > 0.0) || swd / sw >= 0.0;
        };
        LeafBuf<double> eb_v(leaf_buf_n(n_leaves));
        if (eb_ctr) {
            for (std::size_t l = 0; l < n_leaves; ++l) {
                eb_v[l] = (pq != nullptr) ? pq->phi[l] : sym.ebcat_v_cur;
            }
        }
        std::vector<HistBin> qbufs[kGroup];
        if (ug && !eb_ctr && !sym.ug_skip_q) {
            for (std::size_t k = 0; k < ng; ++k) {
                qbufs[k].resize(n_leaves * strides[k]);
                ugain_build_qhist(bins[k], rows, n_root, is_contiguous, leaf_ids, sym.ug_g2.data(),
                                  n_leaves, strides[k], qbufs[k].data(), sym.ug_g2_us);
            }
        }
        thread_local std::vector<HistBin> tls_conv;
        for (std::size_t k = 0; k < ng; ++k) {
            const std::size_t ji = live[j0 + k];
            const CtrScoreJob& job = jobs[ji];
            const CtrCachedCol& col = *job.col;
            const auto& proj = cand_projs[job.proj_idx];
            const std::size_t cplx = proj.complexity();
            const std::size_t n_uniq = col.n_unique_keys;
            const auto nb = static_cast<std::uint16_t>(col.borders.size());
            const std::size_t stride = strides[k];
            const HistBin* hist_f = hists[k];
            const bool direct_f32_trend =
                exp_fast::cfg().light && use_f32_ctr && sym.ebcat.ctr && sym.ebcat_v_cur >= 0.0 &&
                sym.ebcat.ctr_trend && !(sign_gate && job.kind == CtrKind::TargetMean);
            if (use_f32_ctr && !direct_f32_trend) {
                const std::size_t nbins = n_leaves * stride;
                tls_conv.resize(nbins);
                const SymmetricWorkspace::HistBinF32* src = hists_f32[k];
                for (std::size_t i = 0U; i < nbins; ++i) {
                    tls_conv[i] = HistBin{static_cast<double>(src[i].g),
                                          static_cast<double>(src[i].h), src[i].c};
                }
                hist_f = tls_conv.data();
            }

            double denom = 1.0;
            const bool skip_size_reg =
                (exp_fast::cfg().ctrfix || exp_fast::cfg().ctrfix_eb) && eb_ctr;
            const double reg = skip_size_reg ? 0.0 : params.ctr_model_size_reg;
            if (reg > 0.0) {
                const double nd = static_cast<double>(std::max<std::size_t>(n, 1U));
                const double frac_u = static_cast<double>(n_uniq) / nd;
                if (cplx >= 2U) {
                    denom = 1.0 + reg * static_cast<double>(cplx - 1U) *
                                      (std::sqrt(frac_u) + 10.0 / std::sqrt(nd));
                } else {
                    denom = 1.0 + 0.25 * reg * frac_u;
                }
            }

            LeafBuf<double> gl_arr(leaf_buf_n(n_leaves));
            LeafBuf<double> hl_arr(leaf_buf_n(n_leaves));
            LeafBuf<double> ql_arr(leaf_buf_n(n_leaves));
            LeafBuf<std::int32_t> cl_arr(leaf_buf_n(n_leaves));
            CtrSplitCandidate cand;
            // MITER_EXP_EBCAT=ctr: the CTR column's bins get the partition search's empirical-Bayes
            // shrinkage (the same tau2 / shrunken sums / posterior-variance Q, with the same noise
            // variance per leaf), so both categorical families are scored on shrunken statistics.
            // tau2 = 0: no evidence that the CTR bins differ, no candidate from this job.
            const bool eb = eb_ctr;
            if (eb && sym.ebcat.ctr_trend) {
                if (direct_f32_trend) {
                    job_results[ji] = score_ctr_job_trend_t<SymmetricWorkspace::HistBinF32>(
                        hists_f32[k], stride, nb, col.borders.data(), n_leaves, leaf_h, leaf_c,
                        eb_v, ug, lam, min_h, min_c, min_gain, denom, job, proj);
                } else {
                    job_results[ji] = score_ctr_job_trend(hist_f, stride, nb, col.borders.data(),
                                                          n_leaves, leaf_h, leaf_c, eb_v, ug, lam,
                                                          min_h, min_c, min_gain, denom, job, proj);
                    if (sign_gate && job.kind == CtrKind::TargetMean && job_results[ji].valid &&
                        bounced(job_results[ji], hist_f, stride)) {
                        job_results[ji] = CtrSplitCandidate{};
                    }
                }
                continue;
            }
            double eb_tau2 = 0.0;
            LeafBuf<double> eb_m(leaf_buf_n(n_leaves));
            LeafBuf<double> eb_lg(leaf_buf_n(n_leaves));
            LeafBuf<double> eb_negv(leaf_buf_n(n_leaves));
            LeafBuf<double> eb_ps(leaf_buf_n(n_leaves));
            if (eb) {
                eb_tau2 = ebcat_tau2(hist_f, n_leaves, stride, stride, leaf_c, sym.ebcat_v_cur,
                                     eb_m, (pq != nullptr) ? eb_v.data() : nullptr, sh_r, sh_hc,
                                     pq != nullptr && pq->sc_q);
                if (!(eb_tau2 > 0.0)) {
                    job_results[ji] = CtrSplitCandidate{};
                    continue;
                }
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    eb_lg[l] = 0.0;
                    eb_negv[l] = 0.0;
                    if (leaf_c[l] <= 0) {
                        continue;
                    }
                    for (std::size_t b = 0; b < stride; ++b) {
                        const HistBin& hb = hist_f[l * stride + b];
                        if (hb.c > 0) {
                            const double hs = exp_noise::sec_h(hb.g, hb.h, sh_r,
                                                               static_cast<double>(hb.c) * sh_hc);
                            eb_lg[l] += ebcat_shrunk_g(hb.g, hs, eb_m[l], eb_tau2, eb_v[l]);
                            eb_negv[l] -= ebcat_post_var(hs, eb_tau2, eb_v[l]);
                        }
                    }
                }
                if (ug) {
                    ugain_parent_scores(eb_lg, leaf_h, leaf_c, eb_negv, n_leaves, lam, eb_ps,
                                        nullptr, sh_r, sh_hc);
                } else {
                    for (std::size_t l = 0; l < n_leaves; ++l) {
                        eb_ps[l] = (leaf_c[l] > 0 && (leaf_h[l] + lam) > 0.0)
                                       ? (eb_lg[l] * eb_lg[l]) / (leaf_h[l] + lam)
                                       : 0.0;
                    }
                }
            }
            for (std::uint16_t b = 0U; b < nb; ++b) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    const HistBin& hb = hist_f[l * stride + b];
                    if (eb) {
                        if (hb.c > 0) {
                            const double hs = exp_noise::sec_h(hb.g, hb.h, sh_r,
                                                               static_cast<double>(hb.c) * sh_hc);
                            gl_arr[l] += ebcat_shrunk_g(hb.g, hs, eb_m[l], eb_tau2, eb_v[l]);
                            ql_arr[l] -= ebcat_post_var(hs, eb_tau2, eb_v[l]);
                        }
                    } else {
                        gl_arr[l] += hb.g;
                    }
                    hl_arr[l] += hb.h;
                    cl_arr[l] += hb.c;
                }
                double raw_gain = 0.0;
                bool ok = false;
                if (eb) {
                    ok = ug ? eval_multi_leaf_gain_ug(gl_arr, hl_arr, cl_arr, ql_arr, eb_lg, leaf_h,
                                                      leaf_c, eb_negv, eb_ps, n_leaves, lam, min_h,
                                                      min_c, min_gain, raw_gain, nullptr, sh_r,
                                                      sh_hc)
                            : eval_multi_leaf_gain(gl_arr, hl_arr, cl_arr, eb_lg, leaf_h, leaf_c,
                                                   eb_ps, n_leaves, lam, min_h, min_c, min_gain,
                                                   raw_gain);
                    if (ok) {
                        // A gain within rounding of 0 is no gain (as the partition search).
                        double ps = 0.0;
                        for (std::size_t l = 0; l < n_leaves; ++l) {
                            ps += std::fabs(eb_ps[l]);
                        }
                        ok = raw_gain > 1e-12 * ps;
                    }
                } else if (ug) {
                    if (!qbufs[k].empty()) { // empty: ug_skip_q (Q unread, all zeros)
                        for (std::size_t l = 0; l < n_leaves; ++l) {
                            ql_arr[l] += qbufs[k][l * stride + b].g;
                        }
                    }
                    ok = eval_multi_leaf_gain_ug(gl_arr, hl_arr, cl_arr, ql_arr, leaf_g, leaf_h,
                                                 leaf_c, sym.ug_leaf_q, parent_score, n_leaves, lam,
                                                 min_h, min_c, min_gain, raw_gain, pq);
                } else {
                    ok = eval_multi_leaf_gain(gl_arr, hl_arr, cl_arr, leaf_g, leaf_h, leaf_c,
                                              parent_score, n_leaves, lam, min_h, min_c, min_gain,
                                              raw_gain);
                }
                if (ok) {
                    const double scored_gain = raw_gain / denom;
                    if (scored_gain > min_gain && (!cand.valid || scored_gain > cand.gain)) {
                        cand.valid = true;
                        cand.gain = scored_gain;
                        cand.kind = job.kind;
                        cand.prior_id = job.prior_id;
                        cand.prior_value = job.prior_value;
                        cand.bin_idx = static_cast<std::uint8_t>(b);
                        cand.threshold = col.borders[b];
                    }
                }
            }
            if (sign_gate && job.kind == CtrKind::TargetMean && cand.valid &&
                bounced(cand, hist_f, stride)) {
                cand = CtrSplitCandidate{};
            }
            if (cand.valid) {
                cand.proj = proj;
            }
            job_results[ji] = std::move(cand);
        }
    };

    if (group_threads > 1) {
        std::exception_ptr first_exc;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(group_threads)
#endif
        for (std::ptrdiff_t gi = 0; gi < static_cast<std::ptrdiff_t>(n_groups); ++gi) {
            try {
#ifdef _OPENMP
                const auto tid = static_cast<std::size_t>(omp_get_thread_num());
#else
                const std::size_t tid = 0U;
#endif
                score_group(static_cast<std::size_t>(gi), tid);
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical
#endif
                if (!first_exc) {
                    first_exc = std::current_exception();
                }
            }
        }
        if (first_exc) {
            std::rethrow_exception(first_exc);
        }
    } else {
        for (std::size_t gi = 0U; gi < n_groups; ++gi) {
            score_group(gi, 0U);
        }
    }

    if (keep) {
        sym.ctr_prev.swap(sym.ctr_cur);
        if (use_f32_ctr) {
            sym.ctr_prev_f32_buf.swap(sym.ctr_cur_f32_buf);
            sym.ctr_prev_f32_valid = true;
        } else {
            sym.ctr_prev_f32_valid = false;
        }
        sym.ctr_prev_tree = tree_index;
        sym.ctr_prev_depth = depth;
    }

    std::size_t win_job = 0U;
    for (std::size_t ji = 0U; ji < jobs.size(); ++ji) {
        const CtrSplitCandidate& res = job_results[ji];
        if (res.valid && (!best.valid || res.gain > best.gain)) {
            best = res;
            win_job = ji;
        }
    }
    // MITER_EXP_BRD=ctrbrd: J = the jobs whose cuts were scanned (the skipped ones tested nothing),
    // the winner's cut count k = its column's borders.
    sym.ctr_brd_j = live.size();
    sym.ctr_brd_k = best.valid ? jobs[win_job].col->borders.size() : 0U;
    if (best.valid) {
        const CtrCachedCol& win_col = *jobs[win_job].col;
        state.win_ctr_bins.assign(win_col.bins.begin(), win_col.bins.end());
        state.win_ctr_bin_idx = best.bin_idx;
    }
    return best;
}

} // namespace miter::sym_detail
