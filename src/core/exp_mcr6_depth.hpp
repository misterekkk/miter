#pragma once

// MITER_EXP_MCR6=fisher (research switch, off by default; notes/astra_fix_r6/SPEC_CPP.md
// "Multiclass MC_R6_damp", mc_r5.det_depth_fisher_prop with the B5 repair): one tree depth D per
// multiclass fit, from the constant initial prediction P0 and the labels.
//
// Level d = 0..7 of a probe tree: the within-parent pooled label Fisher matrix diag(sum Y) - sum_l
// n_l ybar_l ybar_l^T in Helmert coordinates gives r = min(K-1, 8) channels V (descending
// eigenvectors, weights w_c = lambda_c / lambda_1; stop when lambda_1 <= 1e-12). On the projected
// channels (g = (P0 - Y) V, h = P0 V^2 - (P0 V)^2) each family's best -ln p: numeric ordered cuts
// (cut by the weighted shrunk excess, then the B5 moment-matched chi-square of sum_c w_c gain/nu
// over the split cells, Bonferroni over the valid cuts), binary categoricals (sandwich floor, no
// multiplicity), multi-level categoricals (weighted omnibus ANOVA, prefix cut on the first SVD
// direction for the observed split) and an X-only oblique bank (4 ceil(sqrt p) whitened sparse
// directions, hybrid edges); the observed row and 39 within-parent shuffles of the labels. The
// three family maxima (axis + categorical, oblique, pair) go through ebg_test (median / IQR
// standardization with eight pseudo-draws, family masking, top-one rule, rank <= .025 (B + 1)).
// D = max(1, passed levels), at most 8.
//
// Deviations (MC_PORT.md): the pair family is not probed (its column is 0, masked as absent); the
// oblique bank standardizes the raw numeric values (median-imputed) without the prototype's
// trimming / fences / 2^-20 rounding; the RNG is splitmix (CounterRng), not PCG64.
//
// Sample weights (#58): frequency weights in every count and sum of the probe (leaf and cell
// counts, label Fisher, channel sums, phi, sandwich sums); the shuffles permute the (label,
// weight) pairs among the rows of a parent, so every parent's weighted class totals - and the
// level statistics computed once from the observed labels - stay exact under each shuffle (moving
// the labels alone changed them and made every shuffle look like signal: D = 1). The feature side
// (bins, oblique bank) is X only and unweighted.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/exp_v41.hpp"
#include "core/exp_lookelsewhere.hpp"
#include "core/exp_fast.hpp"
#include "core/exp_mcr6.hpp"
#include "core/exp_stat_hp.hpp"
#include "core/rng.hpp"

namespace miter::exp_mcr6 {

inline constexpr std::uint64_t kPurposeDepthPerm = 0x4D43520DULL;
inline constexpr std::uint64_t kPurposeDepthObl = 0x4D43520EULL;

struct ProbeData {
    std::size_t n = 0U;
    // Ordered (numeric) features: bin codes 0..nb-1 per row.
    std::vector<const std::uint8_t*> num_bins;
    std::vector<int> num_nb;
    // Categorical features: codes 0..nb-1 per row.
    std::vector<const std::uint8_t*> cat_codes;
    std::vector<int> cat_nb;
    // Standardized numeric columns for the oblique bank (eligible: SD > 0), n each.
    std::vector<std::vector<double>> obl_z;
};

struct ProbeResult {
    std::size_t D = 1U;
    std::string log;
};

namespace depth_detail {

inline double satt_logsf(double c, double m, double v) {
    if (m <= 1e-18 || v <= 1e-30 || c <= 0.0) {
        return 0.0;
    }
    const double df = std::max(2.0 * m * m / v, 1e-6);
    return exp_a1::log_chi2_sf(df, std::max(c * (df / m), 0.0));
}

/// Per-leaf (split leaves only) channel statistics of a level.
struct LevelStats {
    std::size_t r = 0U;
    std::size_t Lv = 0U;
    std::vector<double> lc; // Lv
    std::vector<double> lg; // Lv x r
    std::vector<double> lh; // Lv x r
    std::vector<double> lq; // Lv x r (sandwich sums)
    std::vector<double> tp; // Lv x r
    std::vector<double> ph; // r (one phi per channel)
    std::vector<double> R;  // r
    std::vector<double> w;  // r channel weights
    std::vector<double> hc; // r constant hessians (light mode avoids redundant hh array)
};

/// Fast exact twin of eval_ordered without the redundant hh array: hh[(l*nb+b)*r+c] == hc[l*nb+b] * S.hc[c].
/// Uses thread_local scratch and incremental per-leaf caching so leaves with zero count in bin b are skipped.
inline bool eval_ordered_light(const LevelStats& S, const double* hg, const double* hc,
                               std::size_t nb, std::size_t& best_b, double& u) {
    const std::size_t r = S.r;
    const std::size_t Lv = S.Lv;
    if (nb < 2U) {
        return false;
    }
    thread_local std::vector<double> cg;
    thread_local std::vector<double> cc;
    thread_local std::vector<double> leaf_tsel;
    thread_local std::vector<double> leaf_nusel;
    thread_local std::vector<double> leaf_v2;
    thread_local std::vector<std::uint8_t> leaf_any;
    thread_local std::vector<double> shp;
    cg.assign(Lv * r, 0.0);
    cc.assign(Lv, 0.0);
    leaf_tsel.assign(Lv, 0.0);
    leaf_nusel.assign(Lv, 0.0);
    leaf_v2.assign(Lv, 0.0);
    leaf_any.assign(Lv, 0U);
    shp.resize(Lv * r);
    for (std::size_t l = 0; l < Lv; ++l) {
        for (std::size_t c = 0; c < r; ++c) {
            const double R = S.R[c];
            const double lam0 = R * R;
            const double lh = S.lh[l * r + c];
            shp[l * r + c] = lh / (lh + lam0);
        }
    }
    double Tsel = 0.0;
    double nusel = 0.0;
    double v2 = 0.0;
    std::size_t n_any = 0U;
    double best_score = -std::numeric_limits<double>::infinity();
    bool best_pos = false;
    std::size_t k_active = 0U;
    bool found = false;
    best_b = 0U;
    for (std::size_t b = 0; b + 1U < nb; ++b) {
        for (std::size_t l = 0; l < Lv; ++l) {
            const double dw = hc[l * nb + b];
            if (dw == 0.0) {
                continue;
            }
            cc[l] += dw;
            const double* hgp = hg + (l * nb + b) * r;
            double* cgp = cg.data() + l * r;
            for (std::size_t c = 0; c < r; ++c) {
                cgp[c] += hgp[c];
            }
            if (!(S.lc[l] >= 2.0)) {
                continue;
            }
            const double cl = cc[l];
            const double cr = S.lc[l] - cl;
            double lt = 0.0;
            double lnu = 0.0;
            double lv2 = 0.0;
            std::uint8_t lany = 0U;
            if (cl >= 1.0 && cr >= 1.0) {
                for (std::size_t c = 0; c < r; ++c) {
                    const double hcc = S.hc[c];
                    const double hl = cl * hcc;
                    const double lh = S.lh[l * r + c];
                    const double hr = lh - hl;
                    if (!(hl > 1e-12 && hr > 1e-12)) {
                        continue;
                    }
                    lany = 1U;
                    const double gl = cgp[c];
                    const double gr = S.lg[l * r + c] - gl;
                    const double R = S.R[c];
                    const double Lrow = 0.25 * R * R;
                    const double lam0 = R * R;
                    const double tl = sc2(gl, hl, cl * Lrow, R);
                    const double tr = sc2(gr, hr, cr * Lrow, R);
                    const double shl = hl / (hl + lam0);
                    const double shr = hr / (hr + lam0);
                    const double shpp = shp[l * r + c];
                    const double nu = S.ph[c];
                    lt += S.w[c] * std::max(shl * tl + shr * tr - shpp * S.tp[l * r + c], 0.0);
                    const double ns = S.w[c] * nu * std::max(shl + shr - shpp, 0.0);
                    lnu += ns;
                    lv2 += ns * ns;
                }
            }
            leaf_tsel[l] = lt;
            leaf_nusel[l] = lnu;
            leaf_v2[l] = lv2;
            leaf_any[l] = lany;
        }
        // Recompute totals fresh over l = 0..Lv-1 for bit-identical summation order with eval_ordered.
        Tsel = 0.0;
        nusel = 0.0;
        v2 = 0.0;
        n_any = 0U;
        for (std::size_t l = 0; l < Lv; ++l) {
            Tsel += leaf_tsel[l];
            nusel += leaf_nusel[l];
            v2 += leaf_v2[l];
            n_any += static_cast<std::size_t>(leaf_any[l]);
        }
        if (n_any == 0U) {
            continue;
        }
        ++k_active;
        const double ex = Tsel - nusel;
        const bool pos = ex > 0.0;
        const double score =
            pos ? 0.5 * ex * ex / std::max(Tsel, 1e-30) : ex / std::sqrt(std::max(2.0 * v2, 1e-30));
        if (!found || (pos && !best_pos) || (pos == best_pos && score > best_score)) {
            found = true;
            best_pos = pos;
            best_score = score;
            best_b = b;
        }
    }
    if (!found) {
        return false;
    }
    std::fill(cg.begin(), cg.end(), 0.0);
    std::fill(cc.begin(), cc.end(), 0.0);
    for (std::size_t b = 0; b <= best_b; ++b) {
        for (std::size_t l = 0; l < Lv; ++l) {
            const double dw = hc[l * nb + b];
            if (dw == 0.0) {
                continue;
            }
            cc[l] += dw;
            const double* hgp = hg + (l * nb + b) * r;
            double* cgp = cg.data() + l * r;
            for (std::size_t c = 0; c < r; ++c) {
                cgp[c] += hgp[c];
            }
        }
    }
    double q = 0.0;
    double sw = 0.0;
    double sw2 = 0.0;
    for (std::size_t l = 0; l < Lv; ++l) {
        if (!(S.lc[l] >= 2.0)) {
            continue;
        }
        const double cl = cc[l];
        const double cr = S.lc[l] - cl;
        if (!(cl >= 1.0 && cr >= 1.0)) {
            continue;
        }
        for (std::size_t c = 0; c < r; ++c) {
            const double hcc = S.hc[c];
            const double hl = cl * hcc;
            const double hr = S.lh[l * r + c] - hl;
            if (!(hl > 1e-12 && hr > 1e-12)) {
                continue;
            }
            const double gl = cg[l * r + c];
            const double gr = S.lg[l * r + c] - gl;
            const double R = S.R[c];
            const double Lrow = 0.25 * R * R;
            const double gain = std::max(
                sc2(gl, hl, cl * Lrow, R) + sc2(gr, hr, cr * Lrow, R) - S.tp[l * r + c], 0.0);
            q += S.w[c] * gain / std::max(S.ph[c], 1e-30);
            sw += S.w[c];
            sw2 += S.w[c] * S.w[c];
        }
    }
    const double lp =
        std::min(0.0, satt_logsf(q, sw, 2.0 * sw2) + std::log(static_cast<double>(k_active)));
    u = -lp;
    return true;
}

/// Multi-level categorical omnibus (light version: no redundant hh array).
inline bool eval_cat_multi_light(const LevelStats& S, const double* hg, const double* hc,
                                 std::size_t nb, double& u, bool want_mask,
                                 std::vector<char>& mask) {
    const std::size_t r = S.r;
    const std::size_t Lv = S.Lv;
    std::vector<double> catc(nb, 0.0);
    for (std::size_t l = 0; l < Lv; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            catc[b] += hc[l * nb + b];
        }
    }
    std::size_t n_pres = 0U;
    for (std::size_t b = 0; b < nb; ++b) {
        n_pres += (catc[b] > 0.0) ? 1U : 0U;
    }
    if (n_pres < 2U) {
        return false;
    }
    double cw = 0.0;
    double mw = 0.0;
    double vw = 0.0;
    bool any = false;
    for (std::size_t l = 0; l < Lv; ++l) {
        if (!(S.lc[l] >= 2.0)) {
            continue;
        }
        for (std::size_t c = 0; c < r; ++c) {
            const double R = S.R[c];
            const double Lrow = 0.25 * R * R;
            const double hcc = S.hc[c];
            double nact = 0.0;
            double tsum = 0.0;
            for (std::size_t b = 0; b < nb; ++b) {
                const double cb = hc[l * nb + b];
                const double hb = cb * hcc;
                if (cb >= 1.0 && hb > 1e-12) {
                    nact += 1.0;
                    tsum += sc2(hg[(l * nb + b) * r + c], hb, cb * Lrow, R);
                }
            }
            if (nact < 2.0) {
                continue;
            }
            any = true;
            const double t = std::max(tsum - S.tp[l * r + c], 0.0);
            const double ratio = t / std::max(S.ph[c], 1e-30);
            cw += S.w[c] * ratio;
            mw += S.w[c] * (nact - 1.0);
            vw += 2.0 * S.w[c] * S.w[c] * (nact - 1.0);
        }
    }
    if (!any) {
        return false;
    }
    u = -satt_logsf(cw, mw, vw);
    if (!want_mask) {
        return true;
    }
    std::vector<std::size_t> pres;
    for (std::size_t b = 0; b < nb; ++b) {
        if (catc[b] > 0.0) {
            pres.push_back(b);
        }
    }
    const std::size_t mp = pres.size();
    std::vector<double> mu(mp * r, 0.0);
    for (std::size_t q = 0; q < mp; ++q) {
        for (std::size_t c = 0; c < r; ++c) {
            double G = 0.0;
            double C = 0.0;
            for (std::size_t l = 0; l < Lv; ++l) {
                G += hg[(l * nb + pres[q]) * r + c];
                C += hc[l * nb + pres[q]];
            }
            mu[q * r + c] = G / std::max(C * S.hc[c], 1e-12) * std::sqrt(S.w[c]);
        }
    }
    std::vector<double> key(mp, 0.0);
    if (r == 1U) {
        for (std::size_t q = 0; q < mp; ++q) {
            key[q] = mu[q];
        }
    } else {
        for (std::size_t c = 0; c < r; ++c) {
            double m = 0.0;
            for (std::size_t q = 0; q < mp; ++q) {
                m += mu[q * r + c];
            }
            m /= static_cast<double>(mp);
            for (std::size_t q = 0; q < mp; ++q) {
                mu[q * r + c] -= m;
            }
        }
        std::vector<double> A(r * r, 0.0);
        for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
                double s = 0.0;
                for (std::size_t q = 0; q < mp; ++q) {
                    s += mu[q * r + a] * mu[q * r + b];
                }
                A[a * r + b] = s;
            }
        }
        std::vector<double> ew;
        std::vector<double> eV;
        eigh(r, A, ew, eV);
        for (std::size_t q = 0; q < mp; ++q) {
            double s = 0.0;
            for (std::size_t c = 0; c < r; ++c) {
                s += mu[q * r + c] * eV[c * r + (r - 1U)];
            }
            key[q] = s;
        }
    }
    std::vector<std::size_t> ord(mp);
    for (std::size_t q = 0; q < mp; ++q) {
        ord[q] = q;
    }
    std::stable_sort(ord.begin(), ord.end(),
                     [&](std::size_t a, std::size_t b) { return key[a] < key[b]; });
    std::vector<double> og(Lv * mp * r);
    std::vector<double> oc(Lv * mp);
    for (std::size_t l = 0; l < Lv; ++l) {
        for (std::size_t q = 0; q < mp; ++q) {
            const std::size_t b = pres[ord[q]];
            oc[l * mp + q] = hc[l * nb + b];
            for (std::size_t c = 0; c < r; ++c) {
                og[(l * mp + q) * r + c] = hg[(l * nb + b) * r + c];
            }
        }
    }
    std::size_t bb = 0U;
    double uu = 0.0;
    if (!eval_ordered_light(S, og.data(), oc.data(), mp, bb, uu)) {
        return false;
    }
    mask.assign(nb, 0);
    for (std::size_t q = 0; q <= bb; ++q) {
        mask[pres[ord[q]]] = 1;
    }
    return true;
}

/// The ordered evaluator (mc_r5._weighted_eval_ordered_ctot with B5) on histograms hg, hh (Lv x nb
/// x r) and hc (Lv x nb): best cut index b and u = -ln p; false without a valid cut.
inline bool eval_ordered(const LevelStats& S, const double* hg, const double* hh, const double* hc,
                         std::size_t nb, std::size_t& best_b, double& u) {
    const std::size_t r = S.r;
    const std::size_t Lv = S.Lv;
    if (nb < 2U) {
        return false;
    }
    std::vector<double> cg(Lv * r);
    std::vector<double> ch(Lv * r);
    std::vector<double> cc(Lv);
    std::fill(cg.begin(), cg.end(), 0.0);
    std::fill(ch.begin(), ch.end(), 0.0);
    std::fill(cc.begin(), cc.end(), 0.0);
    double best_score = -std::numeric_limits<double>::infinity();
    bool best_pos = false;
    std::size_t k_active = 0U;
    bool found = false;
    best_b = 0U;
    // Two passes: the first finds k_active and the best cut, the second evaluates the B5 test at
    // it.
    for (std::size_t b = 0; b + 1U < nb; ++b) {
        for (std::size_t l = 0; l < Lv; ++l) {
            cc[l] += hc[l * nb + b];
            for (std::size_t c = 0; c < r; ++c) {
                cg[l * r + c] += hg[(l * nb + b) * r + c];
                ch[l * r + c] += hh[(l * nb + b) * r + c];
            }
        }
        double Tsel = 0.0;
        double nusel = 0.0;
        double v2 = 0.0;
        bool any = false;
        for (std::size_t l = 0; l < Lv; ++l) {
            if (!(S.lc[l] >= 2.0)) {
                continue;
            }
            const double cl = cc[l];
            const double cr = S.lc[l] - cl;
            if (!(cl >= 1.0 && cr >= 1.0)) {
                continue;
            }
            for (std::size_t c = 0; c < r; ++c) {
                const double hl = ch[l * r + c];
                const double hr = S.lh[l * r + c] - hl;
                if (!(hl > 1e-12 && hr > 1e-12)) {
                    continue;
                }
                any = true;
                const double gl = cg[l * r + c];
                const double gr = S.lg[l * r + c] - gl;
                const double R = S.R[c];
                const double Lrow = 0.25 * R * R;
                const double lam0 = R * R;
                const double tl = sc2(gl, hl, cl * Lrow, R);
                const double tr = sc2(gr, hr, cr * Lrow, R);
                const double lh = S.lh[l * r + c];
                const double shl = hl / (hl + lam0);
                const double shr = hr / (hr + lam0);
                const double shp = lh / (lh + lam0);
                const double nu = S.ph[c];
                Tsel += S.w[c] * std::max(shl * tl + shr * tr - shp * S.tp[l * r + c], 0.0);
                const double ns = S.w[c] * nu * std::max(shl + shr - shp, 0.0);
                nusel += ns;
                v2 += ns * ns;
            }
        }
        if (!any) {
            continue;
        }
        ++k_active;
        const double ex = Tsel - nusel;
        // Positive excesses rank above any negative one (has_pos), then by score.
        const bool pos = ex > 0.0;
        const double score =
            pos ? 0.5 * ex * ex / std::max(Tsel, 1e-30) : ex / std::sqrt(std::max(2.0 * v2, 1e-30));
        if (!found || (pos && !best_pos) || (pos == best_pos && score > best_score)) {
            found = true;
            best_pos = pos;
            best_score = score;
            best_b = b;
        }
    }
    if (!found) {
        return false;
    }
    // B5 at best_b.
    std::fill(cg.begin(), cg.end(), 0.0);
    std::fill(ch.begin(), ch.end(), 0.0);
    std::fill(cc.begin(), cc.end(), 0.0);
    for (std::size_t b = 0; b <= best_b; ++b) {
        for (std::size_t l = 0; l < Lv; ++l) {
            cc[l] += hc[l * nb + b];
            for (std::size_t c = 0; c < r; ++c) {
                cg[l * r + c] += hg[(l * nb + b) * r + c];
                ch[l * r + c] += hh[(l * nb + b) * r + c];
            }
        }
    }
    double q = 0.0;
    double sw = 0.0;
    double sw2 = 0.0;
    for (std::size_t l = 0; l < Lv; ++l) {
        if (!(S.lc[l] >= 2.0)) {
            continue;
        }
        const double cl = cc[l];
        const double cr = S.lc[l] - cl;
        if (!(cl >= 1.0 && cr >= 1.0)) {
            continue;
        }
        for (std::size_t c = 0; c < r; ++c) {
            const double hl = ch[l * r + c];
            const double hr = S.lh[l * r + c] - hl;
            if (!(hl > 1e-12 && hr > 1e-12)) {
                continue;
            }
            const double gl = cg[l * r + c];
            const double gr = S.lg[l * r + c] - gl;
            const double R = S.R[c];
            const double Lrow = 0.25 * R * R;
            const double gain = std::max(
                sc2(gl, hl, cl * Lrow, R) + sc2(gr, hr, cr * Lrow, R) - S.tp[l * r + c], 0.0);
            q += S.w[c] * gain / std::max(S.ph[c], 1e-30);
            sw += S.w[c];
            sw2 += S.w[c] * S.w[c];
        }
    }
    const double lp =
        std::min(0.0, satt_logsf(q, sw, 2.0 * sw2) + std::log(static_cast<double>(k_active)));
    u = -lp;
    return true;
}

/// Binary categorical: left = rows with code `left_code` (mc_r5._weighted_eval_bincat_ctot).
inline bool eval_bincat(const LevelStats& S, const double* gl_, const double* hl_,
                        const double* cl_, const double* ql_, double& u) {
    const std::size_t r = S.r;
    double cw = 0.0;
    double mw = 0.0;
    double vw = 0.0;
    bool sep = false;
    for (std::size_t l = 0; l < S.Lv; ++l) {
        const double cl = cl_[l];
        const double cr = S.lc[l] - cl;
        sep = sep || (cl > 0.0 && cr > 0.0);
    }
    if (!sep) {
        return false;
    }
    bool any = false;
    for (std::size_t l = 0; l < S.Lv; ++l) {
        if (!(S.lc[l] >= 2.0)) {
            continue;
        }
        const double cl = cl_[l];
        const double cr = S.lc[l] - cl;
        if (!(cl >= 1.0 && cr >= 1.0)) {
            continue;
        }
        for (std::size_t c = 0; c < r; ++c) {
            const double hl = hl_[l * r + c];
            const double lh = S.lh[l * r + c];
            const double hr = lh - hl;
            if (!(hl > 1e-12 && hr > 1e-12)) {
                continue;
            }
            any = true;
            const double gl = gl_[l * r + c];
            const double gr = S.lg[l * r + c] - gl;
            const double R = S.R[c];
            const double Lrow = 0.25 * R * R;
            const double T = std::max(
                sc2(gl, hl, cl * Lrow, R) + sc2(gr, hr, cr * Lrow, R) - S.tp[l * r + c], 0.0);
            const double hle = sec(gl, hl, cl * Lrow, R);
            const double hre = sec(gr, hr, cr * Lrow, R);
            const double ph = S.ph[c];
            const double lhs = std::max(lh, 1e-30);
            double nu = (hr * ph + hl * ph) / lhs;
            const double qr = S.lq[l * r + c] - ql_[l * r + c];
            nu = std::max(nu, (hr * (ql_[l * r + c] / std::max(hle, 1e-30)) +
                               hl * (qr / std::max(hre, 1e-30))) /
                                  lhs);
            cw += S.w[c] * T / std::max(nu, 1e-30);
            mw += S.w[c];
            vw += 2.0 * S.w[c] * S.w[c];
        }
    }
    if (!any) {
        return false;
    }
    u = -satt_logsf(cw, mw, vw);
    return true;
}

/// Multi-level categorical omnibus (mc_r5._weighted_eval_cat_multi_ctot): u and, when want_mask,
/// the left mask of its SVD-ordered prefix cut.
inline bool eval_cat_multi(const LevelStats& S, const double* hg, const double* hh,
                           const double* hc, std::size_t nb, double& u, bool want_mask,
                           std::vector<char>& mask) {
    const std::size_t r = S.r;
    const std::size_t Lv = S.Lv;
    std::vector<double> catc(nb, 0.0);
    for (std::size_t l = 0; l < Lv; ++l) {
        for (std::size_t b = 0; b < nb; ++b) {
            catc[b] += hc[l * nb + b];
        }
    }
    std::size_t n_pres = 0U;
    for (std::size_t b = 0; b < nb; ++b) {
        n_pres += (catc[b] > 0.0) ? 1U : 0U;
    }
    if (n_pres < 2U) {
        return false;
    }
    double cw = 0.0;
    double mw = 0.0;
    double vw = 0.0;
    bool any = false;
    for (std::size_t l = 0; l < Lv; ++l) {
        if (!(S.lc[l] >= 2.0)) {
            continue;
        }
        for (std::size_t c = 0; c < r; ++c) {
            const double R = S.R[c];
            const double Lrow = 0.25 * R * R;
            double nact = 0.0;
            double tsum = 0.0;
            for (std::size_t b = 0; b < nb; ++b) {
                const double hb = hh[(l * nb + b) * r + c];
                if (hc[l * nb + b] >= 1.0 && hb > 1e-12) {
                    nact += 1.0;
                    tsum += sc2(hg[(l * nb + b) * r + c], hb, hc[l * nb + b] * Lrow, R);
                }
            }
            if (nact < 2.0) {
                continue;
            }
            any = true;
            const double t = std::max(tsum - S.tp[l * r + c], 0.0);
            const double ratio = t / std::max(S.ph[c], 1e-30);
            cw += S.w[c] * ratio;
            mw += S.w[c] * (nact - 1.0);
            vw += 2.0 * S.w[c] * S.w[c] * (nact - 1.0);
        }
    }
    if (!any) {
        return false;
    }
    u = -satt_logsf(cw, mw, vw);
    if (!want_mask) {
        return true;
    }
    // Order the present categories by the first left singular vector of the centred
    // sqrt(w)-scaled category means G / H.
    std::vector<std::size_t> pres;
    for (std::size_t b = 0; b < nb; ++b) {
        if (catc[b] > 0.0) {
            pres.push_back(b);
        }
    }
    const std::size_t mp = pres.size();
    std::vector<double> mu(mp * r, 0.0);
    for (std::size_t q = 0; q < mp; ++q) {
        for (std::size_t c = 0; c < r; ++c) {
            double G = 0.0;
            double H = 0.0;
            for (std::size_t l = 0; l < Lv; ++l) {
                G += hg[(l * nb + pres[q]) * r + c];
                H += hh[(l * nb + pres[q]) * r + c];
            }
            mu[q * r + c] = G / std::max(H, 1e-12) * std::sqrt(S.w[c]);
        }
    }
    std::vector<double> key(mp, 0.0);
    if (r == 1U) {
        for (std::size_t q = 0; q < mp; ++q) {
            key[q] = mu[q];
        }
    } else {
        for (std::size_t c = 0; c < r; ++c) {
            double m = 0.0;
            for (std::size_t q = 0; q < mp; ++q) {
                m += mu[q * r + c];
            }
            m /= static_cast<double>(mp);
            for (std::size_t q = 0; q < mp; ++q) {
                mu[q * r + c] -= m;
            }
        }
        std::vector<double> A(r * r, 0.0);
        for (std::size_t a = 0; a < r; ++a) {
            for (std::size_t b = 0; b < r; ++b) {
                double s = 0.0;
                for (std::size_t q = 0; q < mp; ++q) {
                    s += mu[q * r + a] * mu[q * r + b];
                }
                A[a * r + b] = s;
            }
        }
        std::vector<double> ew;
        std::vector<double> eV;
        eigh(r, A, ew, eV);
        for (std::size_t q = 0; q < mp; ++q) {
            double s = 0.0;
            for (std::size_t c = 0; c < r; ++c) {
                s += mu[q * r + c] * eV[c * r + (r - 1U)];
            }
            key[q] = s;
        }
    }
    std::vector<std::size_t> ord(mp);
    for (std::size_t q = 0; q < mp; ++q) {
        ord[q] = q;
    }
    std::stable_sort(ord.begin(), ord.end(),
                     [&](std::size_t a, std::size_t b) { return key[a] < key[b]; });
    std::vector<double> og(Lv * mp * r);
    std::vector<double> oh(Lv * mp * r);
    std::vector<double> oc(Lv * mp);
    for (std::size_t l = 0; l < Lv; ++l) {
        for (std::size_t q = 0; q < mp; ++q) {
            const std::size_t b = pres[ord[q]];
            oc[l * mp + q] = hc[l * nb + b];
            for (std::size_t c = 0; c < r; ++c) {
                og[(l * mp + q) * r + c] = hg[(l * nb + b) * r + c];
                oh[(l * mp + q) * r + c] = hh[(l * nb + b) * r + c];
            }
        }
    }
    std::size_t bb = 0U;
    double uu = 0.0;
    if (!eval_ordered(S, og.data(), oh.data(), oc.data(), mp, bb, uu)) {
        return false;
    }
    mask.assign(nb, 0);
    for (std::size_t q = 0; q <= bb; ++q) {
        mask[pres[ord[q]]] = 1;
    }
    return true;
}

/// Linear-interpolation quantile of sorted v at q.
inline double quantile_sorted(const std::vector<double>& v, double q) {
    const double pos = (static_cast<double>(v.size()) - 1.0) * q;
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1U, v.size() - 1U);
    return v[lo] + (pos - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

/// ebg_test (mc_r2): z is (B + 1) x 3 (axis/categorical, oblique, pair). Returns ok, the winning
/// family w, rank and E.
inline bool ebg_test(const std::vector<std::array<double, 3>>& z, double alpha, int& w, int& rank,
                     double& E) {
    const std::size_t rows = z.size();
    const double B = static_cast<double>(rows) - 1.0;
    const double kIqr = std::log(std::log(4.0) / std::log(4.0 / 3.0));
    std::array<double, 3> med{};
    std::array<double, 3> den{};
    std::array<double, 3> zmax{};
    bool any_pos = false;
    for (std::size_t f = 0; f < 3U; ++f) {
        std::vector<double> col(rows);
        zmax[f] = -std::numeric_limits<double>::infinity();
        for (std::size_t r = 0; r < rows; ++r) {
            col[r] = z[r][f];
            zmax[f] = std::max(zmax[f], col[r]);
            any_pos = any_pos || col[r] > 0.0;
        }
        std::sort(col.begin(), col.end());
        const double lo = quantile_sorted(col, 0.25);
        med[f] = quantile_sorted(col, 0.5);
        const double hi = quantile_sorted(col, 0.75);
        const double s = (hi - lo) / kIqr;
        den[f] = std::sqrt((B * s * s + 8.0) / (B + 8.0));
    }
    std::vector<std::array<double, 3>> Z(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t f = 0; f < 3U; ++f) {
            Z[r][f] = (any_pos && !(zmax[f] > 0.0)) ? -std::numeric_limits<double>::infinity()
                                                    : (z[r][f] - med[f]) / den[f];
        }
    }
    std::vector<double> u(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        u[r] = std::max(Z[r][0], std::max(Z[r][1], Z[r][2]));
    }
    int tst = 0;
    for (int f = 1; f < 3; ++f) {
        if (Z[0][static_cast<std::size_t>(f)] > Z[0][static_cast<std::size_t>(tst)]) {
            tst = f;
        }
    }
    w = tst;
    rank = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        rank += (u[r] >= u[0]) ? 1 : 0;
    }
    std::array<bool, 3> okf{};
    for (std::size_t f = 0; f < 3U; ++f) {
        double cnt = 0.0;
        for (std::size_t r = 0; r < rows; ++r) {
            cnt += (z[r][f] >= z[0][f]) ? 1.0 : 0.0;
        }
        okf[f] = (cnt / static_cast<double>(rows) <= alpha + 1e-12) && zmax[f] > 0.0;
    }
    if (okf[2] && (okf[0] || okf[1])) {
        double mx = -std::numeric_limits<double>::infinity();
        for (std::size_t f = 0; f < 2U; ++f) {
            if (okf[f]) {
                mx = std::max(mx, Z[0][f]);
            }
        }
        if (Z[0][2] <= mx) {
            okf[2] = false;
        }
    }
    if (okf[0] || okf[1] || okf[2]) {
        double best = -std::numeric_limits<double>::infinity();
        for (int f = 0; f < 3; ++f) {
            if (okf[static_cast<std::size_t>(f)] && z[0][static_cast<std::size_t>(f)] > best) {
                best = z[0][static_cast<std::size_t>(f)];
                w = f;
            }
        }
    }
    double mean_null = 0.0;
    for (std::size_t r = 1; r < rows; ++r) {
        mean_null += z[r][static_cast<std::size_t>(w)];
    }
    mean_null /= std::max(B, 1.0);
    E = 2.0 * std::max(0.0, z[0][static_cast<std::size_t>(w)] - mean_null);
    return E > 0.0 && static_cast<double>(rank) <= alpha * (B + 1.0) + 1e-12;
}

struct Oblique {
    std::vector<std::uint8_t> bins; // n
    std::size_t nb = 0U;
    std::vector<double> thr; // thresholds (right on projection >= thr[b])
    std::vector<double> proj;
};

/// The level's X-only oblique bank: 4 ceil(sqrt(p)) directions of arity 2 (p = 2) or uniform 2 / 3,
/// normal coefficients whitened by (corr + 1e-3 I)^(-1/2) (eigen floor 1e-4), unit norm; hybrid
/// thresholds (31 quantiles at floor(j n / 32), 7 interior eighths of the range).
inline std::vector<Oblique> oblique_bank(const ProbeData& pd, CounterRng& rng) {
    const std::size_t p = pd.obl_z.size();
    const std::size_t n = pd.n;
    std::vector<Oblique> out;
    if (p < 2U) {
        return out;
    }
    const auto m = static_cast<std::size_t>(4.0 * std::ceil(std::sqrt(static_cast<double>(p))));
    for (std::size_t t = 0; t < m; ++t) {
        const std::size_t k = (p == 2U) ? 2U : 2U + static_cast<std::size_t>(rng.next_u64() % 2U);
        std::uint32_t f[3] = {0U, 0U, 0U};
        rng.sample_k_distinct(p, k, f);
        double uvec[3];
        for (std::size_t j = 0; j < k; ++j) {
            uvec[j] = rng.next_normal();
        }
        double Rm[9];
        for (std::size_t a = 0; a < k; ++a) {
            for (std::size_t b = 0; b < k; ++b) {
                double s = 0.0;
                const auto& za = pd.obl_z[f[a]];
                const auto& zb = pd.obl_z[f[b]];
                for (std::size_t i = 0; i < n; ++i) {
                    s += za[i] * zb[i];
                }
                Rm[a * k + b] = s / static_cast<double>(n) + ((a == b) ? 1e-3 : 0.0);
            }
        }
        std::vector<double> A(Rm, Rm + k * k);
        std::vector<double> ew;
        std::vector<double> eV;
        eigh(k, A, ew, eV);
        double wv[3] = {0.0, 0.0, 0.0};
        for (std::size_t a = 0; a < k; ++a) {
            double s = 0.0;
            for (std::size_t j = 0; j < k; ++j) {
                double vu = 0.0;
                for (std::size_t b = 0; b < k; ++b) {
                    vu += eV[b * k + j] * uvec[b];
                }
                s += eV[a * k + j] * vu / std::sqrt(std::max(ew[j], 1e-4));
            }
            wv[a] = s;
        }
        double nr = 0.0;
        for (std::size_t a = 0; a < k; ++a) {
            nr += wv[a] * wv[a];
        }
        nr = std::sqrt(nr);
        if (!(nr > 1e-15)) {
            for (std::size_t a = 0; a < k; ++a) {
                wv[a] = uvec[a];
            }
        } else {
            for (std::size_t a = 0; a < k; ++a) {
                wv[a] /= nr;
            }
        }
        Oblique ob;
        ob.proj.assign(n, 0.0);
        for (std::size_t a = 0; a < k; ++a) {
            const auto& z = pd.obl_z[f[a]];
            for (std::size_t i = 0; i < n; ++i) {
                ob.proj[i] += wv[a] * z[i];
            }
        }
        std::vector<double> srt(ob.proj);
        std::sort(srt.begin(), srt.end());
        const double lo = srt.front();
        const double hi = srt.back();
        if (!(hi > lo)) {
            continue;
        }
        std::vector<double> th;
        for (std::size_t j = 1; j < 32U; ++j) {
            const std::size_t idx = (j * n) / 32U;
            if (idx > 0U && idx < n) {
                th.push_back(srt[idx]);
            }
        }
        for (std::size_t j = 1; j < 8U; ++j) {
            th.push_back(lo + (hi - lo) * static_cast<double>(j) / 8.0);
        }
        std::sort(th.begin(), th.end());
        th.erase(std::unique(th.begin(), th.end()), th.end());
        th.erase(std::remove_if(th.begin(), th.end(), [&](double v) { return !(v > lo); }),
                 th.end());
        if (th.empty() || th.size() > 254U) {
            continue;
        }
        ob.thr = th;
        ob.nb = th.size() + 1U;
        ob.bins.assign(n, 0U);
        for (std::size_t i = 0; i < n; ++i) {
            ob.bins[i] = static_cast<std::uint8_t>(
                std::upper_bound(th.begin(), th.end(), ob.proj[i]) - th.begin());
        }
        out.push_back(std::move(ob));
    }
    return out;
}

} // namespace depth_detail

/// v41_sbx research options of the depth probe (MITER_EXP_MCR6 tokens; default = V4).
///   log_more (dlog): diagnostic only, D unchanged. The probe keeps growing past the first failed
///     level (up to max_depth) and logs per level the multinomial log-likelihood gain of the chosen
///     split (G, MLE leaves), the mean / sd of the same gain for the 39 shuffles' own best split
///     (Gn / Gs), the leave-one-out gain (L, Ln: one pseudo-row toward the parent's / the class
///     prior), and the occupied / split parent counts.
///   inter (dint / dintc): the depth counts only levels whose split INTERACTS with the levels above
///     it: the no-three-way-association G2 of (parent x side x class) of the chosen split vs the same
///     statistic of the 39 shuffles' own best splits (pass: rank <= alpha (B + 1), the main test's
///     alpha). dint (rule 1): D = 1 + the deepest such level before the first failed main test;
///     dintc (rule 2): D = 1 + their count. The root always counts (D >= 1).
struct DepthOpts {
    bool log_more = false;
    int inter = 0; // 0 off, 1 dint, 2 dintc
    // v41 occam (dgem / dloo): a level passes only if it also beats the split-search cost
    // ln(max(2, p (n - 1))) in nats: 1 dgem = the Dirichlet-multinomial marginal log-likelihood gain
    // (prior alpha = P0, Gemini's mcdepth_pn), 2 dloo = the leave-one-out log-likelihood gain.
    int occam = 0;
    // the first level the occam gate judges (dgem2 / dloo2: 2 = the main-effect level and the first
    // interaction level stay under the permutation test alone)
    std::size_t occam_from = 0U;
};

/// A_FISHER_PROP depth. P0: the constant initial probabilities (K); y: labels.
inline ProbeResult fisher_depth(const ProbeData& pd, std::size_t K, const double* P0,
                                const double* y, std::uint64_t seed, int n_threads,
                                std::size_t max_depth = 8U, std::size_t n_perm = 39U,
                                double alpha = 0.025, std::size_t r_cap = 8U,
                                const double* w = nullptr, DepthOpts opt = DepthOpts{}) {
    using namespace depth_detail;
    const std::size_t n = pd.n;
    const std::size_t m = K - 1U;
    const std::vector<double> B = helmert(K);
    std::vector<std::uint32_t> leaf(n, 0U);
    std::vector<std::size_t> yi(n);
    for (std::size_t i = 0; i < n; ++i) {
        yi[i] = static_cast<std::size_t>(y[i]);
    }
    std::size_t passes = 0U;
    bool stopped = false; // dlog: a level failed; later levels are logged only
    const bool track = opt.log_more || opt.inter != 0 || opt.occam != 0; // per-draw winners kept
    std::size_t int_deep = 0U;                           // inter: the deepest interacting level + 1
    std::size_t int_cnt = 0U;                            //        and the count of such levels
    ProbeResult res;
    std::string log = "fisher";
    const auto w8p = [&]() { return w; };
    const std::size_t p_num = pd.num_bins.size();
    const std::size_t p_cat = pd.cat_codes.size();
    static_cast<void>(n_threads);
    for (std::size_t d = 0; d < max_depth; ++d) {
        const std::size_t Lv = std::size_t{1} << d;
        std::vector<double> lc(Lv, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            lc[leaf[i]] += wt(w, i);
        }
        bool any_sp = false;
        for (std::size_t l = 0; l < Lv; ++l) {
            any_sp = any_sp || lc[l] >= 2.0;
        }
        if (!any_sp) {
            break;
        }
        // Pooled within-parent label Fisher in Helmert coordinates.
        std::vector<double> Ys(Lv * K, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            Ys[leaf[i] * K + yi[i]] += wt(w, i);
        }
        std::vector<double> Hp(K * K, 0.0);
        for (std::size_t l = 0; l < Lv; ++l) {
            if (!(lc[l] > 0.0)) {
                continue;
            }
            for (std::size_t a = 0; a < K; ++a) {
                Hp[a * K + a] += Ys[l * K + a];
                for (std::size_t b = 0; b < K; ++b) {
                    Hp[a * K + b] -= Ys[l * K + a] * Ys[l * K + b] / lc[l];
                }
            }
        }
        std::vector<double> Hb(m * m, 0.0);
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = 0; b < m; ++b) {
                double s = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    for (std::size_t j = 0; j < K; ++j) {
                        s += B[k * m + a] * Hp[k * K + j] * B[j * m + b];
                    }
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
        std::vector<double> eV;
        eigh(m, Hb, ew, eV);
        const std::size_t r = std::min(m, r_cap);
        std::vector<double> lam(r);
        std::vector<double> V(K * r, 0.0);
        for (std::size_t c = 0; c < r; ++c) {
            lam[c] = std::max(ew[m - 1U - c], 0.0);
            for (std::size_t k = 0; k < K; ++k) {
                double s = 0.0;
                for (std::size_t a = 0; a < m; ++a) {
                    s += B[k * m + a] * eV[a * m + (m - 1U - c)];
                }
                V[k * r + c] = s;
            }
        }
        if (!(lam[0] > 1e-12)) {
            break;
        }
        LevelStats S;
        S.r = r;
        S.Lv = Lv;
        S.lc = lc;
        S.w.resize(r);
        S.R.resize(r);
        for (std::size_t c = 0; c < r; ++c) {
            S.w[c] = lam[c] / lam[0];
            double lo = std::numeric_limits<double>::infinity();
            double hi = -lo;
            for (std::size_t k = 0; k < K; ++k) {
                lo = std::min(lo, V[k * r + c]);
                hi = std::max(hi, V[k * r + c]);
            }
            S.R[c] = std::max(hi - lo, 1e-12);
        }
        // Channel g per class label (P0 constant): g_c(y) = sum_k P0_k V_kc - V_yc; h constant.
        std::vector<double> gy(K * r);
        std::vector<double> hc_(r);
        for (std::size_t c = 0; c < r; ++c) {
            double pv = 0.0;
            double pv2 = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                pv += P0[k] * V[k * r + c];
                pv2 += P0[k] * V[k * r + c] * V[k * r + c];
            }
            hc_[c] = std::max(pv2 - pv * pv, 1e-16);
            for (std::size_t k = 0; k < K; ++k) {
                gy[k * r + c] = pv - V[k * r + c];
            }
        }
        S.hc = hc_;
        // Level statistics (permutation-invariant within parents).
        S.lg.assign(Lv * r, 0.0);
        S.lh.assign(Lv * r, 0.0);
        S.lq.assign(Lv * r, 0.0);
        S.tp.assign(Lv * r, 0.0);
        S.ph.assign(r, 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double wi = wt(w, i);
            for (std::size_t c = 0; c < r; ++c) {
                S.lg[leaf[i] * r + c] += wi * gy[yi[i] * r + c];
                S.lh[leaf[i] * r + c] += wi * hc_[c];
            }
        }
        {
            std::vector<double> gcol(n);
            std::vector<double> hcol(n);
            for (std::size_t c = 0; c < r; ++c) {
                for (std::size_t i = 0; i < n; ++i) {
                    gcol[i] = gy[yi[i] * r + c];
                    hcol[i] = hc_[c];
                }
                S.ph[c] =
                    eb_var_phi_d(n, gcol.data(), hcol.data(), hcol.data(), leaf.data(), Lv, w);
            }
        }
        for (std::size_t l = 0; l < Lv; ++l) {
            for (std::size_t c = 0; c < r; ++c) {
                const double R = S.R[c];
                S.tp[l * r + c] = sc2(S.lg[l * r + c], S.lh[l * r + c], lc[l] * 0.25 * R * R, R);
            }
        }
        // mu per (leaf, channel) for the sandwich residuals.
        std::vector<double> mu(Lv * r, 0.0);
        for (std::size_t q = 0; q < Lv * r; ++q) {
            mu[q] = (S.lh[q] > 0.0) ? S.lg[q] / std::max(S.lh[q], 1e-30) : 0.0;
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t c = 0; c < r; ++c) {
                const double rr = gy[yi[i] * r + c] - hc_[c] * mu[leaf[i] * r + c];
                S.lq[leaf[i] * r + c] += wt(w, i) * rr * rr;
            }
        }
        CounterRng orng(seed, 461231U, d, 0U, kPurposeDepthObl);
        const std::vector<Oblique> bank = oblique_bank(pd, orng);
        std::vector<std::vector<std::size_t>> rows_of(Lv);
        for (std::size_t i = 0; i < n; ++i) {
            rows_of[leaf[i]].push_back(i);
        }
        std::vector<std::array<double, 3>> ztab(n_perm + 1U, {0.0, 0.0, 0.0});
        // Observed splits per family: kind 0 = numeric (feature, cut), 1 = categorical mask,
        // 2 = oblique (bank index, cut).
        int obs_kind = -1;
        std::size_t obs_feat = 0U;
        std::size_t obs_cut = 0U;
        std::vector<char> obs_mask;
        std::size_t obl_feat = 0U;
        std::size_t obl_cut = 0U;
        bool obl_has = false;
        std::vector<std::size_t> ylab(n);
        std::vector<double> wlab;
        // dlog: every draw's family winners (axis / categorical and oblique) and its labels.
        struct PWin {
            int kind = -1;
            std::size_t feat = 0U;
            std::size_t cut = 0U;
            std::vector<char> mask;
            bool ob = false;
            std::size_t ob_t = 0U;
            std::size_t ob_cut = 0U;
        };
        std::vector<PWin> pwin(track ? n_perm + 1U : 0U);
        std::vector<std::vector<std::size_t>> plab(track ? n_perm + 1U : 0U);
        std::vector<std::vector<double>> pw8(track && w != nullptr ? n_perm + 1U : 0U);
        const bool light = exp_fast::cfg().light;
        const bool early_dloo =
            light && opt.occam == 2 && d >= opt.occam_from && !opt.log_more && opt.inter == 0;
        const double tau_s_dloo =
            (early_dloo ? (exp_stat_hp::cfg().on ? exp_stat_hp::cfg().dfcost : 1.0) *
                              std::log(std::max(2.0, static_cast<double>(p_num + p_cat) *
                                                         (static_cast<double>(n) - 1.0)))
                        : 0.0);
        const bool par_perms = light && n_threads > 1 && n * p_num < 20000U;
        static_cast<void>(par_perms);
        bool dloo_skip = false;
#ifdef _OPENMP
        auto run_draw = [&, par_perms, n_threads](std::size_t b0) {
#else
        auto run_draw = [&](std::size_t b0) {
#endif
            std::vector<std::size_t> ylab_l(yi);
            std::vector<double> wlab_l;
            if (w != nullptr) {
                wlab_l.assign(w, w + n);
            }
            if (b0 != 0U) {
                CounterRng prng(seed, 461231U, d, b0, kPurposeDepthPerm);
                for (std::size_t l = 0; l < Lv; ++l) {
                    const auto& rl = rows_of[l];
                    for (std::size_t j = rl.size(); j > 1U; --j) {
                        const auto t = static_cast<std::size_t>(prng.next_u64() % j);
                        std::swap(ylab_l[rl[j - 1U]], ylab_l[rl[t]]);
                        if (w != nullptr) {
                            std::swap(wlab_l[rl[j - 1U]], wlab_l[rl[t]]);
                        }
                    }
                }
            }
            const double* wp = (w != nullptr) ? wlab_l.data() : nullptr;
            std::vector<double> qrow;
            const auto need_qrow = [&] {
                if (!qrow.empty()) {
                    return;
                }
                qrow.resize(n * r);
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t c = 0; c < r; ++c) {
                        const double rr = gy[ylab_l[i] * r + c] - hc_[c] * mu[leaf[i] * r + c];
                        qrow[i * r + c] = wt(wp, i) * rr * rr;
                    }
                }
            };
            double best_ac = 0.0;
            double best_ob = 0.0;
            std::vector<double> fu(p_num, 0.0);
            std::vector<std::size_t> fb(p_num, 0U);
            std::vector<char> fok(p_num, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)                                                      \
    num_threads(n_threads) if (!par_perms && n_threads > 1 && n * p_num >= 20000U)
#endif
            for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(p_num); ++js) {
                const auto j = static_cast<std::size_t>(js);
                const auto nb = static_cast<std::size_t>(pd.num_nb[j]);
                if (nb < 2U) {
                    continue;
                }
                if (light) {
                    thread_local std::vector<double> thg, thcn;
                    thg.assign(Lv * nb * r, 0.0);
                    thcn.assign(Lv * nb, 0.0);
                    const std::uint8_t* bins = pd.num_bins[j];
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::size_t cell = leaf[i] * nb + bins[i];
                        const double wi = wt(wp, i);
                        thcn[cell] += wi;
                        const double* gyp = gy.data() + ylab_l[i] * r;
                        double* hgp = thg.data() + cell * r;
                        for (std::size_t c = 0; c < r; ++c) {
                            hgp[c] += wi * gyp[c];
                        }
                    }
                    std::size_t bb = 0U;
                    double u = 0.0;
                    if (eval_ordered_light(S, thg.data(), thcn.data(), nb, bb, u)) {
                        fu[j] = u;
                        fb[j] = bb;
                        fok[j] = 1;
                    }
                } else {
                    std::vector<double> hg(Lv * nb * r, 0.0);
                    std::vector<double> hh(Lv * nb * r, 0.0);
                    std::vector<double> hcn(Lv * nb, 0.0);
                    const std::uint8_t* bins = pd.num_bins[j];
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::size_t cell = leaf[i] * nb + bins[i];
                        const double wi = wt(wp, i);
                        hcn[cell] += wi;
                        for (std::size_t c = 0; c < r; ++c) {
                            hg[cell * r + c] += wi * gy[ylab_l[i] * r + c];
                            hh[cell * r + c] += wi * hc_[c];
                        }
                    }
                    std::size_t bb = 0U;
                    double u = 0.0;
                    if (eval_ordered(S, hg.data(), hh.data(), hcn.data(), nb, bb, u)) {
                        fu[j] = u;
                        fb[j] = bb;
                        fok[j] = 1;
                    }
                }
            }
            for (std::size_t j = 0; j < p_num; ++j) {
                if (fok[j] != 0 && fu[j] > best_ac) {
                    best_ac = fu[j];
                    if (b0 == 0U) {
                        obs_kind = 0;
                        obs_feat = j;
                        obs_cut = fb[j];
                    }
                    if (track) {
                        pwin[b0].kind = 0;
                        pwin[b0].feat = j;
                        pwin[b0].cut = fb[j];
                    }
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (std::size_t j = 0; j < p_cat; ++j) {
                    const auto nb = static_cast<std::size_t>(pd.cat_nb[j]);
                    const std::uint8_t* codes = pd.cat_codes[j];
                    std::vector<double> cnt(nb, 0.0);
                    for (std::size_t i = 0; i < n; ++i) {
                        cnt[codes[i]] += wt(wp, i);
                    }
                    std::size_t occ = 0U;
                    std::size_t first = nb;
                    for (std::size_t b = 0; b < nb; ++b) {
                        if (cnt[b] > 0.0) {
                            ++occ;
                            first = std::min(first, b);
                        }
                    }
                    if (occ < 2U || ((occ == 2U) != (pass == 0))) {
                        continue;
                    }
                    if (occ == 2U) {
                        need_qrow();
                        std::vector<double> gl(Lv * r, 0.0);
                        std::vector<double> hl(Lv * r, 0.0);
                        std::vector<double> cl(Lv, 0.0);
                        std::vector<double> ql(Lv * r, 0.0);
                        for (std::size_t i = 0; i < n; ++i) {
                            if (codes[i] != first) {
                                continue;
                            }
                            const double wi = wt(wp, i);
                            cl[leaf[i]] += wi;
                            for (std::size_t c = 0; c < r; ++c) {
                                gl[leaf[i] * r + c] += wi * gy[ylab_l[i] * r + c];
                                hl[leaf[i] * r + c] += wi * hc_[c];
                                ql[leaf[i] * r + c] += qrow[i * r + c];
                            }
                        }
                        double u = 0.0;
                        if (eval_bincat(S, gl.data(), hl.data(), cl.data(), ql.data(), u) &&
                            u > best_ac) {
                            best_ac = u;
                            if (b0 == 0U) {
                                obs_kind = 1;
                                obs_feat = j;
                                obs_mask.assign(nb, 0);
                                obs_mask[first] = 1;
                            }
                            if (track) {
                                pwin[b0].kind = 1;
                                pwin[b0].feat = j;
                                pwin[b0].mask.assign(nb, 0);
                                pwin[b0].mask[first] = 1;
                            }
                        }
                        continue;
                    }
                    double u = 0.0;
                    std::vector<char> mask;
                    bool ok_mc = false;
                    if (light) {
                        thread_local std::vector<double> thg, thcn;
                        thg.assign(Lv * nb * r, 0.0);
                        thcn.assign(Lv * nb, 0.0);
                        for (std::size_t i = 0; i < n; ++i) {
                            const std::size_t cell = leaf[i] * nb + codes[i];
                            const double wi = wt(wp, i);
                            thcn[cell] += wi;
                            const double* gyp = gy.data() + ylab_l[i] * r;
                            double* hgp = thg.data() + cell * r;
                            for (std::size_t c = 0; c < r; ++c) {
                                hgp[c] += wi * gyp[c];
                            }
                        }
                        ok_mc = eval_cat_multi_light(S, thg.data(), thcn.data(), nb, u,
                                                     b0 == 0U || track, mask);
                    } else {
                        std::vector<double> hg(Lv * nb * r, 0.0);
                        std::vector<double> hh(Lv * nb * r, 0.0);
                        std::vector<double> hcn(Lv * nb, 0.0);
                        for (std::size_t i = 0; i < n; ++i) {
                            const std::size_t cell = leaf[i] * nb + codes[i];
                            const double wi = wt(wp, i);
                            hcn[cell] += wi;
                            for (std::size_t c = 0; c < r; ++c) {
                                hg[cell * r + c] += wi * gy[ylab_l[i] * r + c];
                                hh[cell * r + c] += wi * hc_[c];
                            }
                        }
                        ok_mc = eval_cat_multi(S, hg.data(), hh.data(), hcn.data(), nb, u,
                                               b0 == 0U || track, mask);
                    }
                    if (ok_mc && u > best_ac) {
                        best_ac = u;
                        if (b0 == 0U) {
                            obs_kind = 1;
                            obs_feat = j;
                            obs_mask = mask;
                        }
                        if (track) {
                            pwin[b0].kind = 1;
                            pwin[b0].feat = j;
                            pwin[b0].mask = mask;
                        }
                    }
                }
            }
            // Oblique bank.
            const std::size_t nbk = bank.size();
            if (light && nbk > 0U) {
                std::vector<double> ou(nbk, 0.0);
                std::vector<std::size_t> obb(nbk, 0U);
                std::vector<char> ook(nbk, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)                                                      \
    num_threads(n_threads) if (!par_perms && n_threads > 1 && n * nbk >= 10000U)
#endif
                for (std::ptrdiff_t ts = 0; ts < static_cast<std::ptrdiff_t>(nbk); ++ts) {
                    const auto t = static_cast<std::size_t>(ts);
                    const std::size_t nb = bank[t].nb;
                    thread_local std::vector<double> thg, thcn;
                    thg.assign(Lv * nb * r, 0.0);
                    thcn.assign(Lv * nb, 0.0);
                    const std::uint8_t* bbins = bank[t].bins.data();
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::size_t cell = leaf[i] * nb + bbins[i];
                        const double wi = wt(wp, i);
                        thcn[cell] += wi;
                        const double* gyp = gy.data() + ylab_l[i] * r;
                        double* hgp = thg.data() + cell * r;
                        for (std::size_t c = 0; c < r; ++c) {
                            hgp[c] += wi * gyp[c];
                        }
                    }
                    std::size_t bb = 0U;
                    double u = 0.0;
                    if (eval_ordered_light(S, thg.data(), thcn.data(), nb, bb, u)) {
                        ou[t] = u;
                        obb[t] = bb;
                        ook[t] = 1;
                    }
                }
                for (std::size_t t = 0; t < nbk; ++t) {
                    if (ook[t] != 0 && ou[t] > best_ob) {
                        best_ob = ou[t];
                        if (b0 == 0U) {
                            obl_has = true;
                            obl_feat = t;
                            obl_cut = obb[t];
                        }
                        if (track) {
                            pwin[b0].ob = true;
                            pwin[b0].ob_t = t;
                            pwin[b0].ob_cut = obb[t];
                        }
                    }
                }
            } else {
                for (std::size_t t = 0; t < nbk; ++t) {
                    const std::size_t nb = bank[t].nb;
                    std::vector<double> hg(Lv * nb * r, 0.0);
                    std::vector<double> hh(Lv * nb * r, 0.0);
                    std::vector<double> hcn(Lv * nb, 0.0);
                    for (std::size_t i = 0; i < n; ++i) {
                        const std::size_t cell = leaf[i] * nb + bank[t].bins[i];
                        const double wi = wt(wp, i);
                        hcn[cell] += wi;
                        for (std::size_t c = 0; c < r; ++c) {
                            hg[cell * r + c] += wi * gy[ylab_l[i] * r + c];
                            hh[cell * r + c] += wi * hc_[c];
                        }
                    }
                    std::size_t bb = 0U;
                    double u = 0.0;
                    if (eval_ordered(S, hg.data(), hh.data(), hcn.data(), nb, bb, u) &&
                        u > best_ob) {
                        best_ob = u;
                        if (b0 == 0U) {
                            obl_has = true;
                            obl_feat = t;
                            obl_cut = bb;
                        }
                        if (track) {
                            pwin[b0].ob = true;
                            pwin[b0].ob_t = t;
                            pwin[b0].ob_cut = bb;
                        }
                    }
                }
            }
            ztab[b0] = {best_ac, best_ob, 0.0};
            if (track) {
                plab[b0] = std::move(ylab_l);
                if (w != nullptr) {
                    pw8[b0] = std::move(wlab_l);
                }
            }
        };
        run_draw(0U);
        if (early_dloo) {
            // Exact early-skip: if neither observed family winner beats tau_s, ok is guaranteed false.
            const auto loo_of = [&](int kind, std::size_t feat, std::size_t cut,
                                    const std::vector<char>& mask) {
                std::vector<std::uint8_t> rt(n, 0U);
                if (kind == 0) {
                    const std::uint8_t* bins = pd.num_bins[feat];
                    for (std::size_t i = 0; i < n; ++i) {
                        rt[i] = (bins[i] > cut) ? 1U : 0U;
                    }
                } else if (kind == 1) {
                    const std::uint8_t* codes = pd.cat_codes[feat];
                    for (std::size_t i = 0; i < n; ++i) {
                        rt[i] = (mask[codes[i]] != 0) ? 0U : 1U;
                    }
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        rt[i] = (bank[feat].bins[i] > cut) ? 1U : 0U;
                    }
                }
                std::vector<double> cp(Lv * K, 0.0);
                std::vector<double> cc2(2U * Lv * K, 0.0);
                std::vector<double> npv(Lv, 0.0);
                std::vector<double> ncv(2U * Lv, 0.0);
                for (std::size_t i = 0; i < n; ++i) {
                    const double wi = wt(w8p(), i);
                    const std::size_t c2 = 2U * leaf[i] + rt[i];
                    cp[leaf[i] * K + yi[i]] += wi;
                    npv[leaf[i]] += wi;
                    cc2[c2 * K + yi[i]] += wi;
                    ncv[c2] += wi;
                }
                double gloo = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double wi = wt(w8p(), i);
                    const std::size_t l = leaf[i];
                    const std::size_t c2 = 2U * l + rt[i];
                    const std::size_t k = yi[i];
                    const double qp = cp[l * K + k] / std::max(npv[l], 1e-300);
                    const double pc = (cc2[c2 * K + k] - wi + qp) / (ncv[c2] - wi + 1.0);
                    const double pp = (cp[l * K + k] - wi + P0[k]) / (npv[l] - wi + 1.0);
                    gloo += wi * (std::log(std::max(pc, 1e-300)) - std::log(std::max(pp, 1e-300)));
                }
                return gloo;
            };
            const PWin& pw0 = pwin[0];
            bool any_pass = false;
            if (pw0.kind >= 0 && loo_of(pw0.kind, pw0.feat, pw0.cut, pw0.mask) > tau_s_dloo) {
                any_pass = true;
            }
            if (!any_pass && pw0.ob && loo_of(2, pw0.ob_t, pw0.ob_cut, pw0.mask) > tau_s_dloo) {
                any_pass = true;
            }
            if (!any_pass) {
                dloo_skip = true;
            }
        }
        if (!dloo_skip) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads) if (par_perms)
#endif
            for (std::ptrdiff_t b0s = 1; b0s <= static_cast<std::ptrdiff_t>(n_perm); ++b0s) {
                run_draw(static_cast<std::size_t>(b0s));
            }
        }
        if (dloo_skip) {
            char buf_s[128];
            (void)std::snprintf(buf_s, sizeof buf_s,
                                " d%zu:r=%zu,dloo_skip=1,u=%.3g/%.3g", d, r, ztab[0][0],
                                ztab[0][1]);
            log += buf_s;
            break;
        }
        int w = 0;
        int rank = 0;
        double E = 0.0;
        bool ok = ebg_test(ztab, alpha, w, rank, E);
        char buf[128];
        (void)std::snprintf(buf, sizeof buf, " d%zu:r=%zu,w=%d,rank=%d,E=%.3g,u=%.3g/%.3g", d, r, w,
                            rank, E, ztab[0][0], ztab[0][1]);
        log += buf;
        bool int_pass = false;
        if (track) {
            // Partition of a family winner: kind 0 numeric, 1 categorical mask, 2 oblique.
            const auto part = [&](int kind, std::size_t feat, std::size_t cut,
                                  const std::vector<char>& mask, std::vector<std::uint8_t>& rt) {
                rt.assign(n, 0U);
                if (kind == 0) {
                    const std::uint8_t* bins = pd.num_bins[feat];
                    for (std::size_t i = 0; i < n; ++i) {
                        rt[i] = (bins[i] > cut) ? 1U : 0U;
                    }
                } else if (kind == 1) {
                    const std::uint8_t* codes = pd.cat_codes[feat];
                    for (std::size_t i = 0; i < n; ++i) {
                        rt[i] = (mask[codes[i]] != 0) ? 0U : 1U;
                    }
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        rt[i] = (bank[feat].bins[i] > cut) ? 1U : 0U;
                    }
                }
            };
            // MLE and leave-one-out log-likelihood gains of a partition under labels lab.
            const auto gains = [&](const std::vector<std::uint8_t>& rt,
                                   const std::vector<std::size_t>& lab, const double* wp,
                                   double& gml, double& gloo) {
                std::vector<double> cp(Lv * K, 0.0);
                std::vector<double> cc2(2U * Lv * K, 0.0);
                std::vector<double> np(Lv, 0.0);
                std::vector<double> nc(2U * Lv, 0.0);
                for (std::size_t i = 0; i < n; ++i) {
                    const double wi = wt(wp, i);
                    const std::size_t c2 = 2U * leaf[i] + rt[i];
                    cp[leaf[i] * K + lab[i]] += wi;
                    np[leaf[i]] += wi;
                    cc2[c2 * K + lab[i]] += wi;
                    nc[c2] += wi;
                }
                gml = 0.0;
                for (std::size_t c2 = 0; c2 < 2U * Lv; ++c2) {
                    for (std::size_t k = 0; k < K; ++k) {
                        const double a = cc2[c2 * K + k];
                        if (a > 0.0) {
                            gml += a * std::log(a / nc[c2]);
                        }
                    }
                }
                for (std::size_t l = 0; l < Lv; ++l) {
                    for (std::size_t k = 0; k < K; ++k) {
                        const double a = cp[l * K + k];
                        if (a > 0.0) {
                            gml -= a * std::log(a / np[l]);
                        }
                    }
                }
                gloo = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    const double wi = wt(wp, i);
                    const std::size_t l = leaf[i];
                    const std::size_t c2 = 2U * l + rt[i];
                    const std::size_t k = lab[i];
                    const double qp = cp[l * K + k] / std::max(np[l], 1e-300);
                    const double pc = (cc2[c2 * K + k] - wi + qp) / (nc[c2] - wi + 1.0);
                    const double pp = (cp[l * K + k] - wi + P0[k]) / (np[l] - wi + 1.0);
                    gloo += wi * (std::log(std::max(pc, 1e-300)) - std::log(std::max(pp, 1e-300)));
                }
            };
            std::vector<std::uint8_t> rt;
            double G = 0.0;
            double Lo = 0.0;
            double Gm = -1.0;
            // Interaction (no-three-way-association) test of the partition with the parents.
            const auto inter = [&](const std::vector<std::uint8_t>& rr,
                                   const std::vector<std::size_t>& lab, const double* wp) {
                std::vector<double> tab(Lv * 2U * K, 0.0);
                for (std::size_t i = 0; i < n; ++i) {
                    tab[(leaf[i] * 2U + rr[i]) * K + lab[i]] += wt(wp, i);
                }
                return exp_v41::threeway(tab, Lv, K);
            };
            // Dirichlet-multinomial marginal log-likelihood gain of a partition (log only): the sum
            // over parents with both sides occupied of L(c_left) + L(c_right) - L(c_parent), prior
            // alpha_k = P0_k (alpha_tot = 1) or Jeffreys (alpha_k = 1/2).
            const auto dmll = [&](const std::vector<std::uint8_t>& rr,
                                  const std::vector<std::size_t>& lab, const double* wp, bool jef) {
                std::vector<double> cc(2U * Lv * K, 0.0);
                std::vector<double> nc(2U * Lv, 0.0);
                for (std::size_t i = 0; i < n; ++i) {
                    const double wi = wt(wp, i);
                    const std::size_t c2 = 2U * leaf[i] + rr[i];
                    cc[c2 * K + lab[i]] += wi;
                    nc[c2] += wi;
                }
                std::vector<double> ak(K, 0.5);
                double at = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    if (!jef) {
                        ak[k] = std::max(P0[k], 1e-6);
                    }
                    at += ak[k];
                }
                double lga = 0.0;
                for (std::size_t k = 0; k < K; ++k) {
                    lga += std::lgamma(ak[k]);
                }
                const auto ml = [&](const double* ck, double nl) {
                    double v = std::lgamma(at) - std::lgamma(nl + at) - lga;
                    for (std::size_t k = 0; k < K; ++k) {
                        v += std::lgamma(ck[k] + ak[k]);
                    }
                    return v;
                };
                std::vector<double> cpar(K, 0.0);
                double s = 0.0;
                for (std::size_t l = 0; l < Lv; ++l) {
                    const double n0 = nc[2U * l];
                    const double n1 = nc[2U * l + 1U];
                    if (n0 > 0.0 && n1 > 0.0) {
                        for (std::size_t k = 0; k < K; ++k) {
                            cpar[k] = cc[(2U * l) * K + k] + cc[(2U * l + 1U) * K + k];
                        }
                        s += ml(&cc[(2U * l) * K], n0) + ml(&cc[(2U * l + 1U) * K], n1) -
                             ml(cpar.data(), n0 + n1);
                    }
                }
                return s;
            };
            exp_v41::Inter ibest;
            exp_v41::Inter iobs;
            double mbest = 0.0;
            double mobs = 0.0;
            double mobs_j = 0.0;
            const auto best_of = [&](std::size_t b, const std::vector<std::size_t>& lab,
                                     const double* wp, double& gbest, double& lbest) {
                gbest = -1.0;
                lbest = 0.0;
                mbest = 0.0;
                ibest = exp_v41::Inter{};
                const PWin& pw = pwin[b];
                for (int f = 0; f < 2; ++f) {
                    if (f == 0 && pw.kind < 0) {
                        continue;
                    }
                    if (f == 1 && !pw.ob) {
                        continue;
                    }
                    if (f == 0) {
                        part(pw.kind, pw.feat, pw.cut, pw.mask, rt);
                    } else {
                        part(2, pw.ob_t, pw.ob_cut, pw.mask, rt);
                    }
                    double g1 = 0.0;
                    double l1 = 0.0;
                    gains(rt, lab, wp, g1, l1);
                    if (g1 > gbest) {
                        gbest = g1;
                        lbest = l1;
                        ibest = inter(rt, lab, wp);
                        if (opt.log_more) {
                            mbest = dmll(rt, lab, wp, false);
                        }
                    }
                }
            };
            {
                const PWin& pw = pwin[0];
                const bool has = (w == 1) ? pw.ob : (pw.kind >= 0);
                if (has) {
                    if (w == 1) {
                        part(2, pw.ob_t, pw.ob_cut, pw.mask, rt);
                    } else {
                        part(pw.kind, pw.feat, pw.cut, pw.mask, rt);
                    }
                    gains(rt, yi, w8p(), G, Lo);
                    iobs = inter(rt, yi, w8p());
                    if (opt.log_more || opt.occam == 1) {
                        mobs = dmll(rt, yi, w8p(), false);
                    }
                    if (opt.log_more) {
                        mobs_j = dmll(rt, yi, w8p(), true);
                    }
                }
                double l_unused = 0.0;
                best_of(0U, yi, w8p(), Gm, l_unused);
            }
            double s1 = 0.0;
            double s2 = 0.0;
            double sl = 0.0;
            double nn = 0.0;
            double si = 0.0;
            std::size_t inull_ge = 0U;
            double si2 = 0.0;
            double sm = 0.0;
            double sm2 = 0.0;
            std::size_t mnull_ge = 0U;
            for (std::size_t b = 1; b <= n_perm; ++b) {
                double gb = 0.0;
                double lb = 0.0;
                best_of(b, plab[b], (w8p() != nullptr) ? pw8[b].data() : nullptr, gb, lb);
                if (gb >= 0.0) {
                    s1 += gb;
                    s2 += gb * gb;
                    sl += lb;
                    si += ibest.stat;
                    si2 += ibest.stat * ibest.stat;
                    sm += mbest;
                    sm2 += mbest * mbest;
                    nn += 1.0;
                }
                inull_ge += (ibest.stat >= iobs.stat) ? 1U : 0U;
                mnull_ge += (mbest >= mobs) ? 1U : 0U;
            }
            const std::size_t irank = 1U + inull_ge;
            if (opt.occam != 0 && ok && d >= opt.occam_from) {
                double df_mult = exp_stat_hp::cfg().on ? exp_stat_hp::cfg().dfcost : 1.0;
                const double tau_s = df_mult * std::log(std::max(
                    2.0, static_cast<double>(p_num + p_cat) * (static_cast<double>(n) - 1.0)));
                ok = ((opt.occam == 1) ? mobs : Lo) > tau_s;
            }
            int_pass = d >= 1U && iobs.parents >= 2U && iobs.stat > 0.0 &&
                       static_cast<double>(irank) <= alpha * static_cast<double>(n_perm + 1U);
            const double gn = (nn > 0.0) ? s1 / nn : 0.0;
            const double gs = (nn > 1.0) ? std::sqrt(std::max(s2 / nn - gn * gn, 0.0) * nn / (nn - 1.0)) : 0.0;
            const double ln = (nn > 0.0) ? sl / nn : 0.0;
            std::size_t occ = 0U;
            for (std::size_t l = 0; l < Lv; ++l) {
                occ += (lc[l] > 0.0) ? 1U : 0U;
            }
            const double inm = (nn > 0.0) ? si / nn : 0.0;
            char b2[300];
            (void)std::snprintf(b2, sizeof b2,
                                ",ok=%d,occ=%zu,G=%.5g,Gm=%.5g,Gn=%.5g,Gs=%.4g,L=%.5g,Ln=%.5g,"
                                "I=%.5g,In=%.5g,idf=%.0f,iu=%.4g,ip=%zu",
                                ok ? 1 : 0, occ, G, Gm, gn, gs, Lo, ln, iobs.stat, inm, iobs.df,
                                iobs.u, iobs.parents);
            if (opt.log_more) {
                log += b2;
                const auto sdv = [&](double a, double a2) {
                    if (nn <= 1.0) {
                        return 0.0;
                    }
                    const double mu = a / nn;
                    return std::sqrt(std::max(a2 / nn - mu * mu, 0.0) * nn / (nn - 1.0));
                };
                char b4[200];
                (void)std::snprintf(b4, sizeof b4, ",Is=%.4g,M=%.5g,Mj=%.5g,Mn=%.5g,Ms=%.4g,Mrk=%zu,pt=%zu",
                                    sdv(si, si2), mobs, mobs_j, (nn > 0.0) ? sm / nn : 0.0, sdv(sm, sm2),
                                    1U + mnull_ge, p_num + p_cat);
                log += b4;
            }
            char b3[48];
            (void)std::snprintf(b3, sizeof b3, ",I=%.4g,irk=%zu", iobs.stat, irank);
            log += b3;
        }
        if (!ok) {
            if (!opt.log_more) {
                break;
            }
            stopped = true;
        }
        std::vector<std::uint8_t> right(n, 0U);
        if (w == 0 && obs_kind == 0) {
            const std::uint8_t* bins = pd.num_bins[obs_feat];
            for (std::size_t i = 0; i < n; ++i) {
                right[i] = (bins[i] > obs_cut) ? 1U : 0U;
            }
        } else if (w == 0 && obs_kind == 1) {
            const std::uint8_t* codes = pd.cat_codes[obs_feat];
            for (std::size_t i = 0; i < n; ++i) {
                right[i] = (obs_mask[codes[i]] != 0) ? 0U : 1U;
            }
        } else if (w == 1 && obl_has) {
            for (std::size_t i = 0; i < n; ++i) {
                right[i] = (bank[obl_feat].bins[i] > obl_cut) ? 1U : 0U;
            }
        } else {
            break;
        }
        std::vector<char> occ_old(Lv, 0);
        std::vector<char> occ_new(2U * Lv, 0);
        std::size_t n_old = 0U;
        std::size_t n_new = 0U;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t nl = (leaf[i] << 1U) | right[i];
            if (occ_old[leaf[i]] == 0) {
                occ_old[leaf[i]] = 1;
                ++n_old;
            }
            if (occ_new[nl] == 0) {
                occ_new[nl] = 1;
                ++n_new;
            }
        }
        if (n_new <= n_old) {
            break;
        }
        for (std::size_t i = 0; i < n; ++i) {
            leaf[i] = (leaf[i] << 1U) | right[i];
        }
        if (!stopped) {
            passes = d + 1U;
            if (int_pass) {
                int_deep = d + 1U;
                ++int_cnt;
            }
        }
    }
    res.D = std::max<std::size_t>(1U, passes);
    if (opt.inter == 1) {
        res.D = std::max<std::size_t>(1U, int_deep);
    } else if (opt.inter == 2) {
        res.D = 1U + int_cnt;
    }
    res.log = log;
    return res;
}

} // namespace miter::exp_mcr6
