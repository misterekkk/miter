#include "core/categorical.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace miter {

namespace {

struct CatGroup {
    double g = 0.0;
    double h = 0.0;
    double score = 0.0;
    std::int32_t c = 0;
    std::int16_t bin = -1; // -1 represents the merged rare group (< min_data_per_group)
};

} // namespace

double ebcat_tau2(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                  const std::int32_t* leaf_c, double v, double* m_out, const double* v_leaf,
                  double sh_r, double sh_hcap, bool sc_q) noexcept {
    // MITER_EXP_SMALLH: a bin's precision is its secant information (sh_r = 0: its h).
    const auto bh = [sh_r, sh_hcap](const HistBin& hb) {
        return exp_noise::sec_h(hb.g, hb.h, sh_r, static_cast<double>(hb.c) * sh_hcap);
    };
    // MITER_EXP_BRD=catsc: the bin's term of D, 2LL_sc of its deviation from the leaf mean.
    const bool scq = sc_q && sh_r > 0.0;
    const auto d_term = [scq, sh_r, sh_hcap](const HistBin& hb, double hb_s, double m) {
        if (scq) {
            return exp_noise::sc_2ll(hb.g - hb_s * m, hb.h, sh_r,
                                     static_cast<double>(hb.c) * sh_hcap);
        }
        const double dm = hb.g / hb_s - m;
        return hb_s * dm * dm;
    };
    if (v_leaf != nullptr) {
        double q_dl = 0.0;
        double df_v = 0.0;
        double w_v = 0.0;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            m_out[l] = 0.0;
            if (leaf_c != nullptr && leaf_c[l] <= 0) {
                continue;
            }
            const HistBin* lb = fh + l * stride;
            double gl = 0.0;
            double hl = 0.0;
            double h2 = 0.0;
            int used = 0;
            for (std::size_t b = 0; b < nb; ++b) {
                if (lb[b].c > 0 && lb[b].h > 0.0) {
                    const double hb = bh(lb[b]);
                    gl += lb[b].g;
                    hl += hb;
                    h2 += hb * hb;
                    ++used;
                }
            }
            if (used == 0 || !(hl > 0.0)) {
                continue;
            }
            const double m = gl / hl;
            m_out[l] = m;
            const double vl = v_leaf[l];
            if (!(vl > 0.0) || !std::isfinite(vl)) {
                continue;
            }
            double dl = 0.0;
            for (std::size_t b = 0; b < nb; ++b) {
                if (lb[b].c > 0 && lb[b].h > 0.0) {
                    dl += d_term(lb[b], bh(lb[b]), m);
                }
            }
            q_dl += dl / vl;
            df_v += static_cast<double>(used - 1);
            w_v += (hl - h2 / hl) / vl;
        }
        if (!(w_v > 0.0)) {
            return 0.0;
        }
        const double tau2 = (q_dl - df_v) / w_v;
        return (tau2 > 0.0 && std::isfinite(tau2)) ? tau2 : 0.0;
    }
    double d_sum = 0.0;
    double df = 0.0;
    double w_sum = 0.0;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        m_out[l] = 0.0;
        if (leaf_c != nullptr && leaf_c[l] <= 0) {
            continue;
        }
        const HistBin* lb = fh + l * stride;
        double gl = 0.0;
        double hl = 0.0;
        double h2 = 0.0;
        int used = 0;
        for (std::size_t b = 0; b < nb; ++b) {
            if (lb[b].c > 0 && lb[b].h > 0.0) {
                const double hb = bh(lb[b]);
                gl += lb[b].g;
                hl += hb;
                h2 += hb * hb;
                ++used;
            }
        }
        if (used == 0 || !(hl > 0.0)) {
            continue;
        }
        const double m = gl / hl;
        m_out[l] = m;
        for (std::size_t b = 0; b < nb; ++b) {
            if (lb[b].c > 0 && lb[b].h > 0.0) {
                d_sum += d_term(lb[b], bh(lb[b]), m);
            }
        }
        df += static_cast<double>(used - 1);
        w_sum += hl - h2 / hl;
    }
    if (!(v > 0.0) || !(w_sum > 0.0)) {
        return 0.0;
    }
    // D / v - df over W / v: (D - df v) / W.
    const double tau2 = (d_sum - df * v) / w_sum;
    return (tau2 > 0.0 && std::isfinite(tau2)) ? tau2 : 0.0;
}

double ebcat_tau2_trend(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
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
        const HistBin* lb = fh + l * stride;
        double gl = 0.0;
        double hl = 0.0;
        double hx = 0.0;
        double h2 = 0.0;
        int used = 0;
        for (std::size_t b = 0; b < nb; ++b) {
            if (lb[b].c > 0 && lb[b].h > 0.0) {
                gl += lb[b].g;
                hl += lb[b].h;
                hx += lb[b].h * x[b];
                h2 += lb[b].h * lb[b].h;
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
            if (lb[b].c > 0 && lb[b].h > 0.0) {
                const double dx = x[b] - xbar;
                sxx += lb[b].h * dx * dx;
                sxy += dx * (lb[b].g - lb[b].h * m);
                h2dx2 += lb[b].h * lb[b].h * dx * dx;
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
            if (lb[b].c > 0 && lb[b].h > 0.0) {
                const double r = lb[b].g / lb[b].h - m - beta * (x[b] - xbar);
                dl += lb[b].h * r * r;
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

CatSplitCandidate find_best_cat_split(const FeatureHistLayout& layout, const HistBin* hist,
                                      double parent_g, double parent_h, std::int32_t parent_c,
                                      const Params& params, double ebcat_v,
                                      bool eb_own_prior) noexcept {
    CatSplitCandidate best;
    if (layout.active_cat_features.empty() || parent_c < 2 * params.min_data_in_leaf) {
        return best;
    }

    const double lam = params.lambda_l2;
    const double min_h = params.min_sum_hessian_in_leaf;
    const std::int32_t min_c = params.min_data_in_leaf;
    const double min_gain = params.min_gain_to_split;
    const double parent_score = (parent_g * parent_g) / (parent_h + lam);

    for (const std::uint32_t f : layout.active_cat_features) {
        const std::uint16_t nb = layout.num_regular_bins[f];
        const HistBin* fh = hist + layout.offsets[f];

        int n_used = 0;
        for (std::uint16_t b = 0; b < nb; ++b) {
            if (fh[b].c > 0) {
                ++n_used;
            }
        }
        if (n_used < 2) {
            continue;
        }

        if (n_used <= params.max_cat_to_onehot) {
            double best_feat_gain = -std::numeric_limits<double>::infinity();
            std::int32_t best_b = -1;
            double best_hl = 0.0;

            for (std::uint16_t b = 0; b < nb; ++b) {
                const std::int32_t cl = fh[b].c;
                if (cl <= 0) {
                    continue;
                }
                const std::int32_t cr = parent_c - cl;
                if (cl < min_c || cr < min_c) {
                    continue;
                }
                const double hl = fh[b].h;
                const double hr = parent_h - hl;
                if (hl < min_h || hr < min_h) {
                    continue;
                }
                const double gl = fh[b].g;
                const double gr = parent_g - gl;
                const double gain = (gl * gl) / (hl + lam) + (gr * gr) / (hr + lam) - parent_score;
                if (gain > best_feat_gain && gain > min_gain) {
                    best_feat_gain = gain;
                    best_b = static_cast<std::int32_t>(b);
                    best_hl = hl;
                }
            }

            if (best_b >= 0 && best_feat_gain > best.gain) {
                best.gain = best_feat_gain;
                best.feature = f;
                best.default_go_left = (best_hl >= (parent_h - best_hl));
                best.left_bitset = CatBitset{};
                for (std::uint16_t b = 0; b < nb; ++b) {
                    const bool go_left = (static_cast<std::int32_t>(b) == best_b) ||
                                         (fh[b].c <= 0 && best.default_go_left);
                    if (go_left) {
                        cat_bitset_set(best.left_bitset, static_cast<std::uint8_t>(b));
                    }
                }
                best.valid = true;
            }
            continue;
        }

        // MITER_EXP_EBCAT: the search runs on the shrunken gradient sums (h and c unchanged);
        // tau2 = 0 means no evidence that the categories differ, so no partition split.
        const bool eb = ebcat_v >= 0.0;
        double eb_tau2 = 0.0;
        double eb_m = 0.0;
        double eb_parent_g = parent_g;
        if (eb) {
            eb_tau2 = ebcat_tau2(fh, 1U, nb, nb, nullptr, ebcat_v, &eb_m);
            if (!(eb_tau2 > 0.0)) {
                continue;
            }
            eb_parent_g = 0.0;
            for (std::uint16_t b = 0; b < nb; ++b) {
                if (fh[b].c > 0) {
                    eb_parent_g += ebcat_shrunk_g(fh[b].g, fh[b].h, eb_m, eb_tau2, ebcat_v);
                }
            }
        }
        const auto bin_g = [&](std::uint16_t b) {
            return eb ? ebcat_shrunk_g(fh[b].g, fh[b].h, eb_m, eb_tau2, ebcat_v) : fh[b].g;
        };

        CatGroup groups[256];
        int n_groups = 0;
        double rare_g = 0.0;
        double rare_h = 0.0;
        std::int32_t rare_c = 0;
        const std::int32_t min_grp = std::max(params.min_data_per_group, 1);

        for (std::uint16_t b = 0; b < nb; ++b) {
            const std::int32_t c = fh[b].c;
            if (c <= 0) {
                continue;
            }
            if (c >= min_grp) {
                groups[n_groups] =
                    CatGroup{bin_g(b), fh[b].h, 0.0, c, static_cast<std::int16_t>(b)};
                ++n_groups;
            } else {
                rare_g += bin_g(b);
                rare_h += fh[b].h;
                rare_c += c;
            }
        }
        if (rare_c > 0) {
            groups[n_groups] = CatGroup{rare_g, rare_h, 0.0, rare_c, -1};
            ++n_groups;
        }
        if (n_groups < 2) {
            continue;
        }

        // MITER_EXP_EBCAT=smooth: the estimated prior replaces cat_smooth and cat_l2 (as on
        // symmetric trees; leaf-wise trees ignored the token: outside audit 2026-12-07, Bug 8).
        const bool own_prior = eb && eb_own_prior;
        const double smooth = own_prior ? 0.0 : params.cat_smooth;
        for (int q = 0; q < n_groups; ++q) {
            const double denom = groups[q].h + smooth;
            groups[q].score = (denom > 0.0) ? (groups[q].g / denom) : 0.0;
        }

        std::sort(groups, groups + n_groups, [](const CatGroup& a, const CatGroup& b) {
            if (a.score != b.score) {
                return a.score < b.score;
            }
            return a.bin < b.bin;
        });

        const double lam2 = lam + (own_prior ? 0.0 : params.cat_l2);
        // The parent is scored with the same L2 as the children, as in the symmetric learner (E19).
        const double parent_score2 = (eb_parent_g * eb_parent_g) / (parent_h + lam2);
        const int lim = std::min(std::max(params.max_cat_threshold, 1), n_groups - 1);
        double best_feat_gain = -std::numeric_limits<double>::infinity();
        int best_dir = -1;
        int best_t = 0;
        double best_hl = 0.0;

        for (int dir = 0; dir < 2; ++dir) {
            double gl = 0.0;
            double hl = 0.0;
            std::int32_t cl = 0;
            for (int t = 1; t <= lim; ++t) {
                const int q = (dir == 0) ? (t - 1) : (n_groups - t);
                gl += groups[q].g;
                hl += groups[q].h;
                cl += groups[q].c;
                const std::int32_t cr = parent_c - cl;
                if (cl < min_c || cr < min_c) {
                    continue;
                }
                const double hr = parent_h - hl;
                if (hl < min_h || hr < min_h) {
                    continue;
                }
                const double gr = eb_parent_g - gl;
                const double gain =
                    (gl * gl) / (hl + lam2) + (gr * gr) / (hr + lam2) - parent_score2;
                if (gain > best_feat_gain && gain > min_gain) {
                    best_feat_gain = gain;
                    best_dir = dir;
                    best_t = t;
                    best_hl = hl;
                }
            }
        }

        // MITER_EXP_EBCAT: a gain within rounding of 0 is no gain.
        if (eb && best_dir >= 0 && !(best_feat_gain > 1e-12 * std::fabs(parent_score2))) {
            best_dir = -1;
        }
        if (best_dir >= 0 && best_feat_gain > best.gain) {
            best.gain = best_feat_gain;
            best.feature = f;
            best.default_go_left = (best_hl >= (parent_h - best_hl));
            best.left_bitset = CatBitset{};

            bool rare_left = false;
            for (int t = 1; t <= best_t; ++t) {
                const int q = (best_dir == 0) ? (t - 1) : (n_groups - t);
                if (groups[q].bin < 0) {
                    rare_left = true;
                } else {
                    cat_bitset_set(best.left_bitset, static_cast<std::uint8_t>(groups[q].bin));
                }
            }
            for (std::uint16_t b = 0; b < nb; ++b) {
                const std::int32_t c = fh[b].c;
                if (c <= 0 && best.default_go_left) {
                    cat_bitset_set(best.left_bitset, static_cast<std::uint8_t>(b));
                } else if (c > 0 && c < min_grp && rare_left) {
                    cat_bitset_set(best.left_bitset, static_cast<std::uint8_t>(b));
                }
            }
            best.valid = true;
        }
    }

    return best;
}

} // namespace miter
