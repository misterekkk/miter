#pragma once

// MITER_EXP_BRD=catanova (research switch, off by default; notes/miter_v2/PORT_CAT.md, piece 4b):
// the BRD v2.1 prototype's two-level ANOVA empirical-Bayes categorical family
// (notes/gemini_brd_v21/sim_brd_v21.py eval_cat_v21) with Gemini's 2026-12-10 fix A2
// (notes/gemini_handoff_2026-12-10/HANDOFF.md Entry 2, notes/gemfix/proto/e2patch.py
// eval_cat_v21_patched): for a self-concordant loss (R > 0) the ANOVA statistics Q_a and q_g are
// sums of the exact self-concordant 2LL (exp_noise::sc_2ll), and the secant information H~ is kept
// only in the DerSimonian-Laird denominators and the shrinkage weights (the prototype's secant
// quadratic form halved Q at large x). For R = 0 (squared loss) H~ = H and the prototype's
// original quadratic form is used (e2patch leaves R = 0 on the original function).
//
// Over the leaves l and the category bins b of one column, with per-(l, b) sums g, h, u (the
// nominal variance unit), L (the smoothness cap) and counts c, leaf sums G_l, H_l, U_l, L_l, C_l
// and the leaves' noise phi_l (Var(g) = phi u):
//   m_l = G_l / H_l, g~ = g - h m_l, h~ = sec_h(g~, h, L) (R > 0, else h),
//   alpha_l = H_l / U_l, w_l = alpha_l / phi_l, W_b = sum_l h~ w_l, G_b = sum_l g~ w_l;
//   the C active bins (W_b > 1e-12), mu = sum G_b / sum W_b;
//   Q_a = sum_b sc_2ll(sum_l (g~ - h mu), sum_l h, sum_l L) * (sum_l h w_l / sum_l h)  (R > 0)
//       = sum_b W_b (G_b / W_b - mu)^2                                                 (R = 0),
//   tau_a^2 = max(0, (Q_a - (C - 1)) / (sum W - sum W^2 / sum W)),
//   alpha_b = B_b (G_b / W_b - mu), B_b = tau_a^2 W_b / (tau_a^2 W_b + 1);
//   leaf x category interactions over the leaves with >= 2 valid cells:
//   q_g = sum_l w_l sum_b sc_2ll(g~ - h alpha_b, h, L)   (R = 0: sum h (g~ / h - alpha_b)^2),
//   w_g = sum_l w_l (sum h~ - sum h~^2 / sum h~), df_g = max(sum_l (cells_l - 1) - (C - 1), 0),
//   tau_g^2 = max(0, (q_g - df_g) / w_g);
//   lp = ln p of the ANOVA: chi2_{C-1}(Q_a), or with df_g >= 1 min(0, min(lp_main, lp_all) + ln 2)
//   with lp_all = chi2_{C-1+df_g}(Q_a + q_g); kappa4 > 0 (MITER_EXP_BRD=pbox) divides both by the
//   Pitman-Box factors (exact Gaussian identity at kappa4 = 0).
// tau_a^2 = tau_g^2 = 0: gated (the column enters Storey's list with lp, but has no partition).
// Otherwise the cells are shrunk, g_shr = h (m_l + alpha_b) + B_lb (g - h (m_l + alpha_b)) with
// B_lb = tau_g^2 h~ alpha_l / (tau_g^2 h~ alpha_l + phi_l); the bins are ordered by alpha_b, or,
// when only the interaction is present (tau_a^2 <= 1e-15, tau_g^2 > 0, > 1 leaf; use_svd), by the
// leading right singular vector of the leaf x bin matrix of standardized shrunk residuals (5 power
// steps from the bin of largest column norm). Every prefix of at most min(lim, C_act - 1) bins of
// that order, from both ends, is a partition; the best by the shrunk 2LL gain T_shr (sum over the
// splittable leaves of sc_2ll(left) + sc_2ll(right) - sc_2ll(parent)) is returned with its raw
// statistics (the noise nu, the information W, W_int and the leaves' chi-square c_tot, c_main).
// Leaves: split iff both children have >= min_c rows and H > 1e-12; a partition is refused if a
// child of any leaf has 1 .. min_c - 1 rows.
//
// Every sum runs in (leaf, bin) order; the only functions are exp_noise::sec_h / sc_2ll,
// exp_a1::log_chi2_sf and sqrt (no new libm calls). Sorting is stable with the bin index as tie
// break, so the result is the same on every platform and thread count.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "core/exp_lookelsewhere.hpp"
#include "core/exp_noise.hpp"

namespace miter::exp_cat {

inline constexpr double kLn2 = 0.69314718055994530942;
// catbin: floor of the Pitman-Box variance factor (kappa4 < 0 shrinks it; the exact variance is
// >= 0, the floor only guards the pooled-kappa4 approximation).
inline constexpr double kVaMin = 1e-12;

/// Inputs: per (leaf, bin) arrays of n_leaves * nb in leaf-major order ([l * nb + b]).
struct AnovaIn {
    std::size_t n_leaves = 0U;
    std::size_t nb = 0U;
    const double* hg = nullptr;
    const double* hh = nullptr;
    const double* hu = nullptr;
    const double* hL = nullptr;
    const std::int32_t* hc = nullptr;
    const double* leaf_g = nullptr;
    const double* leaf_h = nullptr;
    const double* leaf_u = nullptr;
    const double* leaf_L = nullptr;
    const std::int32_t* leaf_c = nullptr;
    const double* phi = nullptr;
    double R = 0.0;
    std::int32_t min_c = 1;
    bool use_svd = true;
    double kappa4 = 0.0;
    int lim = 32; // prefix length cap (the prototype's 32, the engine's max_cat_threshold)
    // MITER_EXP_BRD=catdf: the main-effect test on the EB-weighted statistic sum_b B_b q_b with
    // Satterthwaite's effective degrees of freedom (sum B)^2 / sum B^2 (see cat_anova).
    bool eff_df = false;
    // MITER_EXP_BRD=catpool: the leaf x category test spends degrees of freedom the way the EB
    // shrinks the levels (see cat_anova): a level pulled fully to the mean adds nothing to the
    // removed main effect, so its cells stay in the residual's degrees of freedom.
    bool pool_df = false;
    // MITER_EXP_BRD=catbin (needs catpool): the score form of the test for every loss (the
    // statistics and the EB moments G^2 / H on the raw hessian, as at R = 0; the partition gain
    // keeps the loss's R), referred to the scaled chi-square with its first two null moments:
    // E Q = df, Var Q = 2 df + kappa4 (sum 1 / n_c - (2 C - 1) / N) with n_c in rows and kappa4 the
    // level's pooled standardized excess kurtosis, its sign kept (the caller passes it; < 0 for
    // light-tailed residuals such as balanced binary labels). For squared loss with kappa4 >= 0
    // this is catpool with pbox. notes/catbin/REPORT.md.
    bool score = false;
};

struct AnovaOut {
    bool none = true;  // the prototype's None: fewer than 2 categories carry information
    bool gated = true; // no between-category variance (tau_a^2 = tau_g^2 = 0) or no partition
    double lp = 0.0;   // ln p of the ANOVA (Storey's list and the -ln p currency)
    double q_a = 0.0;  // main-effect statistic
    double q_g = 0.0;  // leaf x category statistic
    double df_g = 0.0; // its degrees of freedom
    int c_eff = 0;     // active categories
    double tau_a2 = 0.0;
    double tau_g2 = 0.0;
    bool svd = false;                 // the order came from the singular vector
    std::vector<std::uint16_t> order; // the bin order (ascending key)
    std::vector<std::uint8_t> left;   // nb flags: 1 = the bin is in the chosen prefix
    double T = 0.0;                   // shrunk 2LL gain of the partition (ranking statistic)
    double T_raw = 0.0;
    double nu = 0.0;
    double W = 0.0;
    double W_int = 0.0;
    double c_tot = 0.0;
    double c_main = 0.0;
    int s = 0;           // splittable leaves
    double h_left = 0.0; // total hessian of the prefix bins
};

// The prototype's sc_2ll_arr / secant_h_arr (H floored at 1e-30) on the engine's functions; a cap
// L > 0 gives the prototype's descent-lemma floor and secant cap. L <= 0 (sample weights, no cap
// known) keeps the engine's convention: no floor, no cap.
inline double sc2(double G, double H, double L, double R) noexcept {
    return exp_noise::sc_2ll(G, std::max(H, 1e-30), R, L);
}

inline double sech(double G, double H, double L, double R) noexcept {
    return exp_noise::sec_h(G, std::max(H, 1e-30), R, L);
}

inline AnovaOut cat_anova_impl(const AnovaIn& in);

/// The ANOVA over the leaves' cells. A leaf without rows (leaf_c <= 0) carries nothing: its cells
/// are read as zeros whatever the caller's buffer holds there (the engine's histogram build never
/// writes an empty leaf's cells, so they hold stale, thread-count dependent values; issue #36).
inline AnovaOut cat_anova(const AnovaIn& in) {
    const std::size_t nl = in.n_leaves;
    const std::size_t nb = in.nb;
    bool dirty = false;
    for (std::size_t l = 0; l < nl && !dirty; ++l) {
        if (in.leaf_c[l] > 0) {
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = l * nb + b;
            if (in.hc[i] != 0 || in.hg[i] != 0.0 || in.hh[i] != 0.0 || in.hu[i] != 0.0 ||
                in.hL[i] != 0.0) {
                dirty = true;
                break;
            }
        }
    }
    if (!dirty) {
        return cat_anova_impl(in);
    }
    std::vector<double> hg(in.hg, in.hg + nl * nb);
    std::vector<double> hh(in.hh, in.hh + nl * nb);
    std::vector<double> hu(in.hu, in.hu + nl * nb);
    std::vector<double> hL(in.hL, in.hL + nl * nb);
    std::vector<std::int32_t> hc(in.hc, in.hc + nl * nb);
    for (std::size_t l = 0; l < nl; ++l) {
        if (in.leaf_c[l] > 0) {
            continue;
        }
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = l * nb + b;
            hg[i] = hh[i] = hu[i] = hL[i] = 0.0;
            hc[i] = 0;
        }
    }
    AnovaIn clean = in;
    clean.hg = hg.data();
    clean.hh = hh.data();
    clean.hu = hu.data();
    clean.hL = hL.data();
    clean.hc = hc.data();
    return cat_anova_impl(clean);
}

inline AnovaOut cat_anova_impl(const AnovaIn& in) {
    AnovaOut out;
    const std::size_t nl = in.n_leaves;
    const std::size_t nb = in.nb;
    const double R = in.R;
    // catbin: the ANOVA's statistics and EB moments in the score (quadratic) form G^2 / H on the
    // raw hessian, i.e. at R = 0 (for R = 0 nothing changes); the partition gain keeps R.
    const double Ra = in.score ? 0.0 : R;
    const auto at = [nb](std::size_t l, std::size_t b) { return l * nb + b; };
    std::vector<std::int64_t> tot_c(nb, 0);
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            tot_c[b] += in.hc[at(l, b)];
        }
    }
    std::vector<std::uint16_t> used;
    for (std::size_t b = 0; b < nb; ++b) {
        if (tot_c[b] > 0) {
            used.push_back(static_cast<std::uint16_t>(b));
        }
    }
    const std::size_t c_act = used.size();
    if (c_act < 2U) {
        return out;
    }
    std::vector<double> m_l(nl);
    std::vector<double> alpha_leaf(nl);
    std::vector<double> inv_v(nl);
    for (std::size_t l = 0; l < nl; ++l) {
        m_l[l] = (in.leaf_h[l] > 0.0) ? in.leaf_g[l] / std::max(in.leaf_h[l], 1e-30) : 0.0;
        alpha_leaf[l] = (in.leaf_u[l] > 0.0 && in.leaf_h[l] > 0.0)
                            ? in.leaf_h[l] / std::max(in.leaf_u[l], 1e-30)
                            : 1.0;
        inv_v[l] = (in.phi[l] > 0.0) ? alpha_leaf[l] / std::max(in.phi[l], 1e-30) : 0.0;
    }
    const std::size_t nc = nl * nb;
    std::vector<double> g_cent(nc);
    std::vector<double> hh_dl(nc);
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = at(l, b);
            g_cent[i] = in.hg[i] - in.hh[i] * m_l[l];
            if (Ra > 0.0) {
                hh_dl[i] =
                    (in.hc[i] > 0 && in.hh[i] > 0.0) ? sech(g_cent[i], in.hh[i], in.hL[i], R) : 0.0;
            } else {
                hh_dl[i] = in.hh[i];
            }
        }
    }
    std::vector<double> w_cat(nb, 0.0);
    std::vector<double> g_cat(nb, 0.0);
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            w_cat[b] += hh_dl[at(l, b)] * inv_v[l];
            g_cat[b] += g_cent[at(l, b)] * inv_v[l];
        }
    }
    std::vector<std::uint8_t> act(nb, 0U);
    int c_eff = 0;
    double sum_w = 0.0;
    double sum_g = 0.0;
    double sum_w2 = 0.0;
    for (std::size_t b = 0; b < nb; ++b) {
        if (w_cat[b] > 1e-12) {
            act[b] = 1U;
            ++c_eff;
            sum_w += w_cat[b];
            sum_g += g_cat[b];
            sum_w2 += w_cat[b] * w_cat[b];
        }
    }
    if (c_eff < 2) {
        return out;
    }
    out.none = false;
    out.c_eff = c_eff;
    const double mu_a = sum_g / sum_w;
    double q_a = 0.0;
    std::vector<double> q_bin(nb, 0.0); // catdf: each bin's share of Q_a
    if (Ra > 0.0) {
        // Fix A2: each bin's exact self-concordant 2LL about the weighted mean.
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] == 0U) {
                continue;
            }
            double gs = 0.0;
            double hs = 0.0;
            double ls = 0.0;
            double hw = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                const std::size_t i = at(l, b);
                gs += g_cent[i] - in.hh[i] * mu_a;
                hs += in.hh[i];
                ls += in.hL[i];
                hw += in.hh[i] * inv_v[l];
            }
            const double iv = (hs > 1e-18) ? hw / std::max(hs, 1e-30) : 0.0;
            q_bin[b] = sc2(gs, hs, ls, R) * iv;
            q_a += q_bin[b];
        }
    } else {
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] != 0U) {
                const double y = g_cat[b] / w_cat[b];
                q_bin[b] = w_cat[b] * (y - mu_a) * (y - mu_a);
                q_a += q_bin[b];
            }
        }
    }
    const double denom_a = sum_w - sum_w2 / sum_w;
    const double tau_a2 =
        (denom_a > 0.0) ? std::max(0.0, (q_a - (static_cast<double>(c_eff) - 1.0)) / denom_a) : 0.0;
    std::vector<double> alpha_hat(nb, 0.0);
    for (std::size_t b = 0; b < nb; ++b) {
        if (act[b] != 0U) {
            const double ba = (tau_a2 * w_cat[b]) / std::max(tau_a2 * w_cat[b] + 1.0, 1e-30);
            alpha_hat[b] = ba * (g_cat[b] / std::max(w_cat[b], 1e-30) - mu_a);
        }
    }
    // catpool: each level's share of the shrunk main effect's degrees of freedom,
    // kappa_b = (2 B_b - B_b^2) (1 - W_b / sum W) (the trace of the EB fit's hat matrix about the
    // weighted mean: C - 1 when every B_b = 1, 0 when every level is pulled to the mean), and the
    // matching share of Q_a, sum_b (2 B_b - B_b^2) q_b (= Q_a - the residual of the shrunk fit).
    double df_a_shr = 0.0;
    double q_a_shr = 0.0;
    if (in.pool_df) {
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] == 0U) {
                continue;
            }
            const double ba = (tau_a2 * w_cat[b]) / std::max(tau_a2 * w_cat[b] + 1.0, 1e-30);
            const double k = 2.0 * ba - ba * ba;
            df_a_shr += k * (1.0 - w_cat[b] / sum_w);
            q_a_shr += k * q_bin[b];
        }
    }
    double tau_g2 = 0.0;
    double q_g = 0.0;
    double df_g = 0.0;
    std::vector<std::uint8_t> valid(nc, 0U);
    if (nl > 1U) {
        std::vector<int> u_cnt(nl, 0);
        bool any_l = false;
        for (std::size_t l = 0; l < nl; ++l) {
            for (std::size_t b = 0; b < nb; ++b) {
                const std::size_t i = at(l, b);
                valid[i] = (in.hc[i] > 0 && hh_dl[i] > 0.0 && in.phi[l] > 0.0 && in.leaf_c[l] > 0)
                               ? 1U
                               : 0U;
                u_cnt[l] += valid[i];
            }
            any_l = any_l || u_cnt[l] >= 2;
        }
        if (any_l) {
            double w_g = 0.0;
            double dsum = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                if (u_cnt[l] < 2) {
                    continue;
                }
                double ql = 0.0;
                double hl = 0.0;
                double hl2 = 0.0;
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::size_t i = at(l, b);
                    if (valid[i] == 0U) {
                        continue;
                    }
                    if (Ra > 0.0) {
                        ql += sc2(g_cent[i] - in.hh[i] * alpha_hat[b], in.hh[i], in.hL[i], R);
                    } else {
                        const double r = g_cent[i] / std::max(hh_dl[i], 1e-30) - alpha_hat[b];
                        ql += hh_dl[i] * r * r;
                    }
                    hl += hh_dl[i];
                    hl2 += hh_dl[i] * hh_dl[i];
                }
                q_g += ql * inv_v[l];
                w_g += (hl - hl2 / std::max(hl, 1e-30)) * inv_v[l];
                dsum += static_cast<double>(u_cnt[l] - 1);
            }
            // catpool: q_g is the residual of the SHRUNK main effect, so it keeps the degrees of
            // freedom the shrinkage did not spend: sum_l (cells_l - 1) - sum_b kappa_b.
            df_g = std::max(dsum - (in.pool_df ? df_a_shr : static_cast<double>(c_eff) - 1.0), 0.0);
            if (df_g >= 1.0 && w_g > 0.0) {
                tau_g2 = std::max(0.0, (q_g - df_g) / w_g);
            }
        }
    }
    // catdf: rare levels carry little information, and their EB weight B_b says how much. The
    // main-effect statistic sum_b B_b q_b (each q_b ~ chi2_1-like under the null) is referred to
    // Satterthwaite's scaled chi-square: scale sum B^2 / sum B, degrees of freedom (sum B)^2 /
    // sum B^2 (C - 1 when every B_b is equal, fewer when rare levels are shrunk away). No main
    // effect (tau_a^2 = 0, every B_b = 0): statistic and degrees of freedom 0.
    double df_a = static_cast<double>(c_eff) - 1.0;
    double q_a_t = q_a;
    if (in.eff_df) {
        double sb = 0.0;
        double sb2 = 0.0;
        double qw = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] == 0U) {
                continue;
            }
            const double ba = (tau_a2 * w_cat[b]) / std::max(tau_a2 * w_cat[b] + 1.0, 1e-30);
            sb += ba;
            sb2 += ba * ba;
            qw += ba * q_bin[b];
        }
        if (sb2 > 0.0) {
            df_a = std::min(sb * sb / sb2, static_cast<double>(c_eff) - 1.0);
            q_a_t = qw / (sb2 / sb);
        } else {
            df_a = 0.0;
            q_a_t = 0.0;
        }
    }
    // The joint (main + leaf x category) test. catpool: the shrunk main effect's share plus the
    // residual of the shrunk fit, on its df_a_shr + df_g degrees of freedom (= sum_l (cells_l - 1),
    // the full within-leaf level test). Without it, the unshrunk Q_a (C - 1) plus the residual of
    // the shrunk fit counts the shrunk-away part of the main effect twice (null p-values far too
    // small at depth >= 1; notes/catpool/calib_null.txt).
    const double df_tot = in.pool_df ? df_a_shr + df_g : df_a + df_g;
    const double q_tot = in.pool_df ? q_a_shr + q_g : q_a_t + ((df_g >= 1.0) ? q_g : 0.0);
    double lp = 0.0;
    if (in.kappa4 > 0.0 || in.score) {
        // Pitman-Box: Var_H0(Q) = 2 df + kappa4 (sum 1 / n_c - (2 C - 1) / N).
        std::vector<double> n_cell(nc);
        std::vector<double> n_cat(nb, 0.0);
        for (std::size_t l = 0; l < nl; ++l) {
            for (std::size_t b = 0; b < nb; ++b) {
                const std::size_t i = at(l, b);
                // catbin: cell sizes in rows (the Pitman-Box term kappa4 / n_c is a cell's
                // fourth cumulant over its variance squared for rows of equal variance).
                n_cell[i] = (!in.score && in.hc[i] > 0 && in.hu[i] > 0.0)
                                ? in.hh[i] * in.hh[i] / std::max(in.hu[i], 1e-30)
                                : static_cast<double>(in.hc[i]);
                n_cat[b] += n_cell[i];
            }
        }
        double n_tot = 0.0;
        double inv_na = 0.0;
        for (std::size_t b = 0; b < nb; ++b) {
            if (act[b] != 0U) {
                n_tot += n_cat[b];
                inv_na += 1.0 / std::max(n_cat[b], 1.0);
            }
        }
        n_tot = std::max(n_tot, 1.0);
        inv_na -= (2.0 * c_eff - 1.0) / n_tot;
        const double va =
            std::max(1.0 + in.kappa4 * std::max(inv_na, 0.0) / std::max(2.0 * df_a, 1e-12), kVaMin);
        const double lp_main = (df_a > 0.0) ? exp_a1::log_chi2_sf(df_a / va, q_a_t / va) : 0.0;
        if (df_g >= 1.0) {
            double inv_nt = 0.0;
            double sub = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                double n_leaf = 0.0;
                double c_leaf = 0.0;
                for (std::size_t b = 0; b < nb; ++b) {
                    const std::size_t i = at(l, b);
                    const bool vc =
                        in.hc[i] > 0 && hh_dl[i] > 0.0 && in.phi[l] > 0.0 && in.leaf_c[l] > 0;
                    if (vc) {
                        n_leaf += n_cell[i];
                        c_leaf += 1.0;
                        inv_nt += 1.0 / std::max(n_cell[i], 1.0);
                    }
                }
                if (n_leaf > 0.0) {
                    sub += (2.0 * c_leaf - 1.0) / std::max(n_leaf, 1.0);
                }
            }
            inv_nt -= sub;
            const double vt = std::max(
                1.0 + in.kappa4 * std::max(inv_nt, 0.0) / std::max(2.0 * df_tot, 1e-12), kVaMin);
            const double lp_all = exp_a1::log_chi2_sf(df_tot / vt, q_tot / vt);
            lp = std::min(0.0, std::min(lp_main, lp_all) + kLn2);
        } else {
            lp = lp_main;
        }
    } else {
        const double lp_main = (df_a > 0.0) ? exp_a1::log_chi2_sf(df_a, q_a_t) : 0.0;
        if (df_g >= 1.0) {
            const double lp_all = exp_a1::log_chi2_sf(df_tot, q_tot);
            lp = std::min(0.0, std::min(lp_main, lp_all) + kLn2);
        } else {
            lp = lp_main;
        }
    }
    out.lp = lp;
    out.q_a = q_a;
    out.q_g = q_g;
    out.df_g = df_g;
    out.tau_a2 = tau_a2;
    out.tau_g2 = tau_g2;
    if (tau_a2 <= 0.0 && tau_g2 <= 0.0) {
        return out;
    }
    // Shrunk cells.
    std::vector<double> g_shr(nc, 0.0);
    std::vector<double> lg_shr(nl, 0.0);
    for (std::size_t l = 0; l < nl; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            const std::size_t i = at(l, b);
            const double base = in.hh[i] * (m_l[l] + alpha_hat[b]);
            const double th = tau_g2 * (hh_dl[i] * alpha_leaf[l]);
            const double bg =
                (in.hc[i] > 0 && hh_dl[i] > 0.0) ? th / std::max(th + in.phi[l], 1e-30) : 0.0;
            g_shr[i] = (in.hc[i] > 0 && in.hh[i] > 0.0) ? base + bg * (in.hg[i] - base) : 0.0;
            lg_shr[l] += g_shr[i];
        }
    }
    // Order of the used bins.
    std::vector<double> key(c_act);
    if (in.use_svd && tau_a2 <= 1e-15 && tau_g2 > 0.0 && nl > 1U) {
        out.svd = true;
        std::vector<double> rm(nl * c_act);
        std::vector<double> cn(c_act, 0.0);
        for (std::size_t l = 0; l < nl; ++l) {
            const double ml = lg_shr[l] / std::max(in.leaf_h[l], 1e-30);
            for (std::size_t k = 0; k < c_act; ++k) {
                const std::size_t i = at(l, used[k]);
                const double hu = hh_dl[i];
                const double sc = (hu > 0.0) ? std::sqrt(inv_v[l] / std::max(hu, 1e-30)) : 0.0;
                rm[l * c_act + k] = (g_shr[i] - in.hh[i] * ml) * sc;
            }
        }
        for (std::size_t l = 0; l < nl; ++l) {
            for (std::size_t k = 0; k < c_act; ++k) {
                cn[k] += rm[l * c_act + k] * rm[l * c_act + k];
            }
        }
        std::size_t k0 = 0U;
        for (std::size_t k = 1; k < c_act; ++k) {
            if (cn[k] > cn[k0]) {
                k0 = k;
            }
        }
        std::vector<double> v(c_act, 0.0);
        v[k0] = 1.0;
        std::vector<double> uv(nl);
        std::vector<double> vn(c_act);
        for (int it = 0; it < 5; ++it) {
            double un = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                double s = 0.0;
                for (std::size_t k = 0; k < c_act; ++k) {
                    s += rm[l * c_act + k] * v[k];
                }
                uv[l] = s;
                un += s * s;
            }
            un = std::sqrt(un);
            if (un <= 1e-15) {
                break;
            }
            double vnn = 0.0;
            for (std::size_t k = 0; k < c_act; ++k) {
                double s = 0.0;
                for (std::size_t l = 0; l < nl; ++l) {
                    s += rm[l * c_act + k] * (uv[l] / un);
                }
                vn[k] = s;
                vnn += s * s;
            }
            vnn = std::sqrt(vnn);
            if (vnn <= 1e-15) {
                break;
            }
            for (std::size_t k = 0; k < c_act; ++k) {
                v[k] = vn[k] / vnn;
            }
        }
        key = v;
    } else {
        for (std::size_t k = 0; k < c_act; ++k) {
            key[k] = alpha_hat[used[k]];
        }
    }
    std::vector<std::size_t> idx(c_act);
    std::iota(idx.begin(), idx.end(), std::size_t{0});
    std::stable_sort(idx.begin(), idx.end(),
                     [&key](std::size_t a, std::size_t b) { return key[a] < key[b]; });
    out.order.resize(c_act);
    for (std::size_t k = 0; k < c_act; ++k) {
        out.order[k] = used[idx[k]];
    }
    // Prefix partitions from both ends.
    const std::size_t lim =
        std::min<std::size_t>(static_cast<std::size_t>(std::max(in.lim, 1)), c_act - 1U);
    const std::int32_t min_c = in.min_c;
    bool found = false;
    int best_dir = 0;
    std::size_t best_t = 0U;
    std::vector<double> gl_s(nl);
    std::vector<double> gl_raw(nl);
    std::vector<double> hl(nl);
    std::vector<double> ul(nl);
    std::vector<double> ll(nl);
    std::vector<std::int64_t> cl(nl);
    for (int dir = 0; dir < 2; ++dir) {
        std::fill(gl_s.begin(), gl_s.end(), 0.0);
        std::fill(gl_raw.begin(), gl_raw.end(), 0.0);
        std::fill(hl.begin(), hl.end(), 0.0);
        std::fill(ul.begin(), ul.end(), 0.0);
        std::fill(ll.begin(), ll.end(), 0.0);
        std::fill(cl.begin(), cl.end(), 0);
        for (std::size_t t = 0; t < lim; ++t) {
            const std::size_t b = (dir == 0) ? out.order[t] : out.order[c_act - 1U - t];
            for (std::size_t l = 0; l < nl; ++l) {
                const std::size_t i = at(l, b);
                gl_s[l] += g_shr[i];
                gl_raw[l] += in.hg[i];
                hl[l] += in.hh[i];
                ul[l] += in.hu[i];
                ll[l] += in.hL[i];
                cl[l] += in.hc[i];
            }
            bool bad = false;
            bool any_split = false;
            for (std::size_t l = 0; l < nl; ++l) {
                const std::int64_t cr = in.leaf_c[l] - cl[l];
                const double hr = in.leaf_h[l] - hl[l];
                bad = bad || (cl[l] > 0 && cl[l] < min_c) || (cr > 0 && cr < min_c);
                any_split =
                    any_split || (cl[l] >= min_c && cr >= min_c && hl[l] > 1e-12 && hr > 1e-12);
            }
            if (bad || !any_split) {
                continue;
            }
            double t_shr = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                const std::int64_t cr = in.leaf_c[l] - cl[l];
                const double hr = in.leaf_h[l] - hl[l];
                if (cl[l] >= min_c && cr >= min_c && hl[l] > 1e-12 && hr > 1e-12) {
                    const double lr = in.leaf_L[l] - ll[l];
                    t_shr += std::max(sc2(gl_s[l], hl[l], ll[l], R) +
                                          sc2(lg_shr[l] - gl_s[l], hr, lr, R) -
                                          sc2(lg_shr[l], in.leaf_h[l], in.leaf_L[l], R),
                                      0.0);
                }
            }
            if (found && !(t_shr > out.T)) {
                continue;
            }
            found = true;
            best_dir = dir;
            best_t = t;
            out.T = t_shr;
            double t_raw = 0.0;
            double nu = 0.0;
            double w_sp = 0.0;
            double w_sp2 = 0.0;
            double c_tot = 0.0;
            double so_z = 0.0;
            double s_om = 0.0;
            int s_sp = 0;
            double h_left = 0.0;
            for (std::size_t l = 0; l < nl; ++l) {
                h_left += hl[l];
                const std::int64_t cr = in.leaf_c[l] - cl[l];
                const double hr = in.leaf_h[l] - hl[l];
                if (!(cl[l] >= min_c && cr >= min_c && hl[l] > 1e-12 && hr > 1e-12)) {
                    continue;
                }
                const double gr = in.leaf_g[l] - gl_raw[l];
                const double ur = in.leaf_u[l] - ul[l];
                const double lr = in.leaf_L[l] - ll[l];
                const double tl = std::max(sc2(gl_raw[l], hl[l], ll[l], R) + sc2(gr, hr, lr, R) -
                                               sc2(in.leaf_g[l], in.leaf_h[l], in.leaf_L[l], R),
                                           0.0);
                const double ql = (ul[l] * in.phi[l]) / std::max(hl[l], 1e-30);
                const double qr = (ur * in.phi[l]) / std::max(hr, 1e-30);
                const double nul = (hr * ql + hl[l] * qr) / std::max(in.leaf_h[l], 1e-30);
                const double hle = sech(gl_raw[l], hl[l], ll[l], R);
                const double hre = sech(gr, hr, lr, R);
                const double wb = (hle * hre) / std::max(hle + hre, 1e-30);
                const double nb_ = std::max(nul, 1e-30);
                t_raw += tl;
                nu += nul;
                w_sp += wb;
                w_sp2 += wb * wb;
                c_tot += tl / nb_;
                const double sgn =
                    (gr / std::max(hr, 1e-30) - gl_raw[l] / std::max(hl[l], 1e-30) >= 0.0) ? 1.0
                                                                                           : -1.0;
                const double om = wb / nb_;
                so_z += std::sqrt(om) * sgn * std::sqrt(std::max(tl / nb_, 0.0));
                s_om += om;
                ++s_sp;
            }
            out.T_raw = t_raw;
            out.nu = nu;
            out.s = s_sp;
            out.W = w_sp;
            out.W_int = (s_sp > 1) ? std::max(w_sp - w_sp2 / std::max(w_sp, 1e-30), 0.0) : 0.0;
            out.c_tot = c_tot;
            out.c_main = (s_sp > 1) ? (so_z * so_z) / std::max(s_om, 1e-30) : c_tot;
            out.h_left = h_left;
        }
    }
    if (!found) {
        return out;
    }
    out.gated = false;
    out.left.assign(nb, 0U);
    for (std::size_t t = 0; t <= best_t; ++t) {
        const std::size_t b = (best_dir == 0) ? out.order[t] : out.order[c_act - 1U - t];
        out.left[b] = 1U;
    }
    return out;
}

} // namespace miter::exp_cat
