#include "core/categorical.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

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
                  const std::int32_t* leaf_c, double v, double* m_out,
                  const double* v_leaf) noexcept {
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
                    gl += lb[b].g;
                    hl += lb[b].h;
                    h2 += lb[b].h * lb[b].h;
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
                    const double dm = lb[b].g / lb[b].h - m;
                    dl += lb[b].h * dm * dm;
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
                gl += lb[b].g;
                hl += lb[b].h;
                h2 += lb[b].h * lb[b].h;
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
                const double dm = lb[b].g / lb[b].h - m;
                d_sum += lb[b].h * dm * dm;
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

bool ebcat_pool(const HistBin* fh, std::size_t n_leaves, std::size_t stride, std::size_t nb,
                const std::int32_t* leaf_c, const double* v_leaf, double* m_out, double* gt_out,
                double* pv_out, double* nv_out, int total_gate, const EbVarShare* share,
                double* raw_out) noexcept {
    const auto used = [&](std::size_t l, std::size_t b) {
        const HistBin& hb = fh[l * stride + b];
        const double vl = v_leaf[l];
        return (leaf_c == nullptr || leaf_c[l] > 0) && hb.c > 0 && hb.h > 0.0 && vl > 0.0 &&
               std::isfinite(vl);
    };
    for (std::size_t l = 0; l < n_leaves; ++l) {
        m_out[l] = 0.0;
        double gl = 0.0;
        double hl = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            gt_out[l * stride + b] = 0.0;
            pv_out[l * stride + b] = 0.0;
            if (nv_out != nullptr) {
                nv_out[l * stride + b] = 0.0;
            }
            if (used(l, b)) {
                gl += fh[l * stride + b].g;
                hl += fh[l * stride + b].h;
            }
        }
        if (hl > 0.0) {
            m_out[l] = gl / hl;
        }
    }
    const auto dev = [&](std::size_t l, std::size_t b) {
        const HistBin& hb = fh[l * stride + b];
        return hb.g / hb.h - m_out[l];
    };
    // tau_g^2: cells of one bin around the bin's precision-weighted mean (weights h / v_l).
    double q_g = 0.0;
    double df_g = 0.0;
    double w_g = 0.0;
    for (std::size_t b = 0; b < nb; ++b) {
        double s1 = 0.0;
        double s2 = 0.0;
        double sd = 0.0;
        int k = 0;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (used(l, b)) {
                const double w = fh[l * stride + b].h / v_leaf[l];
                s1 += w;
                s2 += w * w;
                sd += w * dev(l, b);
                ++k;
            }
        }
        if (k < 2) {
            continue;
        }
        const double db = sd / s1;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (used(l, b)) {
                const double w = fh[l * stride + b].h / v_leaf[l];
                const double e = dev(l, b) - db;
                q_g += w * e * e;
            }
        }
        df_g += static_cast<double>(k - 1);
        w_g += s1 - s2 / s1;
    }
    double tau_g = (w_g > 0.0) ? (q_g - df_g) / w_g : 0.0;
    // MITER_EXP_EBCAT=share: this table's raw moment in noise units (vbar = H-weighted mean v_l).
    double hv = 0.0;
    double hsum = 0.0;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            if (used(l, b)) {
                hv += fh[l * stride + b].h * v_leaf[l];
                hsum += fh[l * stride + b].h;
            }
        }
    }
    const double vbar = (hsum > 0.0) ? hv / hsum : 0.0;
    const double rho = (vbar > 0.0 && df_g > 0.0 && w_g > 0.0)
                           ? tau_g / vbar
                           : std::numeric_limits<double>::quiet_NaN();
    const double rho_var = 2.0 * df_g / (w_g * vbar * w_g * vbar);
    if (raw_out != nullptr) {
        raw_out[0] = (std::isfinite(rho) && std::isfinite(rho_var))
                         ? rho
                         : std::numeric_limits<double>::quiet_NaN();
        raw_out[1] = std::isfinite(raw_out[0]) ? rho_var : std::numeric_limits<double>::quiet_NaN();
    }
    if (total_gate == 3 && share != nullptr && std::isfinite(rho) && std::isfinite(rho_var)) {
        const double k = (share->omega2 > 0.0) ? share->omega2 / (share->omega2 + rho_var) : 0.0;
        tau_g = (share->mu + k * (rho - share->mu)) * vbar;
    }
    if (!(tau_g > 0.0) || !std::isfinite(tau_g)) {
        tau_g = 0.0;
    }
    // tau_a^2: the bins' pooled means D_b (noise s_b = 1 / P_b) around their weighted mean.
    double u = 0.0;
    double u2 = 0.0;
    double ud = 0.0;
    int n_b = 0;
    double pb[256];
    double db_arr[256];
    double dvar[256]; // sampling variance of D_b: sum w*^2 s2 / P_b^2
    const auto bin_pass = [&]() {
        u = 0.0;
        u2 = 0.0;
        ud = 0.0;
        n_b = 0;
        for (std::size_t b = 0; b < nb && b < 256U; ++b) {
            double p = 0.0;
            double sd = 0.0;
            double w2s = 0.0;
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (used(l, b)) {
                    const double s2c = v_leaf[l] / fh[l * stride + b].h;
                    const double w = 1.0 / (s2c + tau_g);
                    p += w;
                    sd += w * dev(l, b);
                    w2s += w * w * s2c;
                }
            }
            pb[b] = p;
            dvar[b] = (p > 0.0) ? w2s / (p * p) : 0.0;
            db_arr[b] = (p > 0.0) ? sd / p : 0.0;
            if (p > 0.0) {
                u += p;
                u2 += p * p;
                ud += p * db_arr[b];
                ++n_b;
            }
        }
    };
    bin_pass();
    if (n_b < 1 || !(u > 0.0)) {
        return false;
    }
    double abar = ud / u;
    double q_a = 0.0;
    for (std::size_t b = 0; b < nb && b < 256U; ++b) {
        if (pb[b] > 0.0) {
            const double e = db_arr[b] - abar;
            q_a += pb[b] * e * e;
        }
    }
    const double w_a = u - u2 / u;
    double tau_a = (w_a > 0.0) ? (q_a - static_cast<double>(n_b - 1)) / w_a : 0.0;
    if (!(tau_a > 0.0) || !std::isfinite(tau_a)) {
        tau_a = 0.0;
    }
    if (total_gate == 1 || total_gate == 2) {
        // MITER_EXP_EBCAT=tot: one evidence gate. The total between-cell variance tau^2 = tau_a^2 +
        // tau_g^2 is the full table's moment estimate (all sum_l (bins_l - 1) df, truncated once,
        // as the per-cell model); the two marginal moments only decide its split. Two separately
        // truncated estimates would make "some evidence" about 3/4 likely under the null.
        double q_t = 0.0;
        double df_t = 0.0;
        double w_t = 0.0;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            double hl = 0.0;
            double h2 = 0.0;
            int k = 0;
            for (std::size_t b = 0; b < nb; ++b) {
                if (used(l, b)) {
                    const double h = fh[l * stride + b].h;
                    const double e = dev(l, b);
                    q_t += h * e * e / v_leaf[l];
                    hl += h;
                    h2 += h * h;
                    ++k;
                }
            }
            if (k > 0 && hl > 0.0) {
                df_t += static_cast<double>(k - 1);
                w_t += (hl - h2 / hl) / v_leaf[l];
            }
        }
        double tau_t = (w_t > 0.0) ? (q_t - df_t) / w_t : 0.0;
        tau_t = (tau_t > 0.0 && std::isfinite(tau_t)) ? tau_t : 0.0;
        if (total_gate == 1 && !(tau_t > 0.0)) {
            return false;
        }
        double ra = (w_a > 0.0) ? (q_a - static_cast<double>(n_b - 1)) / w_a : 0.0;
        double rg = (w_g > 0.0) ? (q_g - df_g) / w_g : 0.0;
        ra = (ra > 0.0 && std::isfinite(ra)) ? ra : 0.0;
        rg = (rg > 0.0 && std::isfinite(rg)) ? rg : 0.0;
        const double share = (ra + rg > 0.0) ? ra / (ra + rg) : 0.5;
        tau_g = (1.0 - share) * tau_t;
        bin_pass(); // P_b, D_b and their variances under the new tau_g^2
        if (n_b < 1 || !(u > 0.0)) {
            return false;
        }
        abar = ud / u;
        if (total_gate == 1) {
            tau_a = share * tau_t;
        } else {
            // "totg": alpha keeps its own (sharper) moment, re-estimated under the new weights.
            double q_a2 = 0.0;
            for (std::size_t b = 0; b < nb && b < 256U; ++b) {
                if (pb[b] > 0.0) {
                    const double e = db_arr[b] - abar;
                    q_a2 += pb[b] * e * e;
                }
            }
            const double w_a2 = u - u2 / u;
            tau_a = (w_a2 > 0.0) ? (q_a2 - static_cast<double>(n_b - 1)) / w_a2 : 0.0;
            tau_a = (tau_a > 0.0 && std::isfinite(tau_a)) ? tau_a : 0.0;
        }
    }
    if (!(tau_a > 0.0) && !(tau_g > 0.0)) {
        return false;
    }
    for (std::size_t b = 0; b < nb && b < 256U; ++b) {
        if (!(pb[b] > 0.0)) {
            continue;
        }
        const double sb = 1.0 / pb[b];
        const double ka = (tau_a > 0.0) ? tau_a / (tau_a + sb) : 0.0;
        const double ab = abar + ka * (db_arr[b] - abar);
        const double va = ka * sb; // Var(alpha_b | data) = tau_a^2 s_b / (tau_a^2 + s_b)
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (!used(l, b)) {
                continue;
            }
            const double h = fh[l * stride + b].h;
            const double s2 = v_leaf[l] / h;
            const double c = (tau_g > 0.0) ? tau_g / (tau_g + s2) : 0.0;
            const double post = m_out[l] + ab + c * (dev(l, b) - ab);
            const double pvar = (1.0 - c) * (1.0 - c) * va + c * s2;
            gt_out[l * stride + b] = h * post;
            pv_out[l * stride + b] = h * h * pvar;
            if (nv_out != nullptr) {
                // post - m = (1 - c) a_b + c d_lb: its noise from D_b and d_lb (weights fixed).
                const double wc = 1.0 / (s2 + tau_g);
                const double cov = wc * s2 / pb[b];
                const double a1 = (1.0 - c) * ka;
                nv_out[l * stride + b] =
                    h * h * (a1 * a1 * dvar[b] + c * c * s2 + 2.0 * a1 * c * cov);
            }
        }
    }
    return true;
}

CatSplitCandidate find_best_cat_split(const FeatureHistLayout& layout, const HistBin* hist,
                                      double parent_g, double parent_h, std::int32_t parent_c,
                                      const Params& params, double ebcat_v) noexcept {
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

        const double smooth = params.cat_smooth;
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

        const double lam2 = lam + params.cat_l2;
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

void EbVarPool::accumulate(double r, double v) noexcept {
    const double p = 1.0 / (v + anchor);
    double pk = p;
    for (int k = 0; k < kTerms; ++k) {
        pa[k] += pk;
        pb[k] += pk * r;
        pk *= p;
    }
    min_va = std::min(min_va, v + anchor);
}

void EbVarPool::add(double r, double v) {
    if (!std::isfinite(r) || !(v > 0.0) || !std::isfinite(v)) {
        return;
    }
    const double w = 1.0 / v;
    s1 += w;
    s2 += w * w;
    sx += w * r;
    sxx += w * r * r;
    rho.push_back(r);
    var.push_back(v);
    accumulate(r, v);
}

bool EbVarPool::prior(EbVarShare& out) noexcept {
    const double n = static_cast<double>(rho.size());
    const double wd = (s1 > 0.0) ? s1 - s2 / s1 : 0.0;
    if (!(n >= 2.0) || !(wd > 0.0)) {
        return false;
    }
    const double q = sxx - sx * sx / s1;
    const double om = (q - (n - 1.0)) / wd;
    out.omega2 = (om > 0.0 && std::isfinite(om)) ? om : 0.0;
    double delta = out.omega2 - anchor;
    if (!(std::abs(delta) <= kRatio * min_va)) {
        anchor = out.omega2;
        min_va = std::numeric_limits<double>::infinity();
        std::fill(pa, pa + kTerms, 0.0);
        std::fill(pb, pb + kTerms, 0.0);
        for (std::size_t j = 0; j < rho.size(); ++j) {
            accumulate(rho[j], var[j]);
        }
        ++rebuilds;
        delta = 0.0;
    }
    double sw = pa[0];
    double swx = pb[0];
    if (delta != 0.0) {
        double t = 1.0;
        sw = 0.0;
        swx = 0.0;
        for (int k = 0; k < kTerms; ++k) {
            sw += t * pa[k];
            swx += t * pb[k];
            t *= -delta;
        }
    }
    out.mu = swx / sw;
    return std::isfinite(out.mu);
}

} // namespace miter
