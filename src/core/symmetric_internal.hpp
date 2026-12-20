// Internal to the symmetric (oblivious) tree learner: shared types and the functions the
// split searches in symmetric_{axis,ctr,efb,oblique}.cpp export to symmetric_tree.cpp.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && !defined(MITER_NO_AVX2)
#include <immintrin.h>
#endif

#include "core/categorical.hpp"
#include "core/ctr.hpp"
#include "core/exp_brd.hpp"
#include "core/exp_fast.hpp"
#include "core/exp_noise.hpp"
#include "core/histogram.hpp"
#include "core/leaf_id.hpp"
#include "core/oblique.hpp"
#include "core/simd_math.hpp"
#include "core/symmetric_tree.hpp"
#include "core/tree_learner.hpp"
#include "data/dataset.hpp"
#include "util/fast_div.hpp"

namespace miter::sym_detail {

constexpr std::size_t kSymMaxLeaves = 256U; // max_depth <= 8 => 2^8 = 256 leaves
constexpr std::int32_t kMissingProjSentinel = std::numeric_limits<std::int32_t>::min();
constexpr std::uint8_t kMissingBinSentinel = static_cast<std::uint8_t>(kObliqueBins);
constexpr std::uint64_t kPurposeExtraTrees = 3U;

// MITER_EXP_UGAIN=pq: the level's noise model (core/exp_noise.hpp). phi[l] = parent leaf l's
// posterior noise per unit hessian, d0 = the level's prior degrees of freedom. A child's Q becomes
// exp_noise::child_q (pooled noise) and a parent's Q its H * phi. nullptr = UGAIN's own Q.
// sh_r > 0 (MITER_EXP_SMALLH): every H below is the secant information exp_noise::sec_h(G, H,
// sh_r), in the gain's denominator and in the pooled Q = H phi alike.
struct UgNoise {
    const double* phi = nullptr;
    double d0 = std::numeric_limits<double>::infinity();
    double sh_r = 0.0;
    double sh_hcap = 0.0; // SMALLH: sup h per row (the cap of sec_h is rows * sh_hcap); 0 = none
    bool sc_q = false;    // MITER_EXP_BRD=catsc: EBCAT's D from sc_2ll (ebcat_tau2)
    bool snd_bin = false; // MITER_EXP_BRD=sparsebin: sandwich floor on binary categoricals
    // MITER_EXP_BRD=phi: phi is per raw hessian unit (exp_noise::eb_var_phi), so a unit's pooled
    // noise is H phi with its raw H; SMALLH's secant H~ stays in the gain's denominator only.
    bool q_raw_h = false;
    // MITER_EXP_BRD=welch (regression): a child's noise Q is at least its Bessel-corrected
    // within-child Welch floor (exp_brd::welch_floor_q; mu = the parents' G / H).
    bool welch = false;
    const double* mu = nullptr;
};

inline UgNoise ug_noise_of(const SymmetricWorkspace& sym) noexcept {
    UgNoise pq;
    if (sym.ug_pq_active) {
        pq.phi = sym.ug_phi.data();
        pq.d0 = sym.ug_d0;
        pq.sh_r = sym.sh_r;
        pq.sh_hcap = sym.sh_hcap;
        pq.sc_q = sym.brd.catsc;
        pq.snd_bin = sym.brd.sparsebin;
        pq.q_raw_h = sym.brd.phi && sym.brd_u_ratio > 0.0;
        pq.welch = sym.brd.welch && sym.brd_reg;
        pq.mu = sym.ug_mu.data();
    }
    return pq;
}

inline double ug_child_q(const UgNoise* pq, std::size_t l, double g, double h, std::int32_t c,
                         double q) noexcept {
    if (pq != nullptr && pq->welch) {
        const double qm = exp_noise::child_q(
            pq->phi[l], pq->d0, g,
            pq->q_raw_h ? h
                        : exp_noise::sec_h(g, h, pq->sh_r, static_cast<double>(c) * pq->sh_hcap),
            static_cast<double>(c), q);
        return std::max(qm, exp_brd::welch_floor_q(g, h, static_cast<double>(c), q, pq->mu[l]));
    }
    return (pq == nullptr)
               ? q
               : exp_noise::child_q(
                     pq->phi[l], pq->d0, g,
                     pq->q_raw_h
                         ? h
                         : exp_noise::sec_h(g, h, pq->sh_r, static_cast<double>(c) * pq->sh_hcap),
                     static_cast<double>(c), q);
}

// The denominator of a debiased score (G^2 - Q) / (H + lam): H, or under MITER_EXP_SMALLH
// (sh_r > 0) the secant information sec_h(G, H, sh_r).
// L = the unit's smoothness cap (rows * sup h, 0 = none).
inline double ug_den(double g, double h, double lam, double sh_r, double L = 0.0) noexcept {
    return exp_noise::sec_h(g, h, sh_r, L) + lam;
}

// Exact 32-bit unsigned division floor((64 * d) / R) without 64-bit FastDiv64 when
// 64 < R < 2^31 and 0 <= d < R (which holds for k_proj <= 3 whenever range < 2^31).
//
// Proof: let M = floor((64 * 2^32) / R) < 2^32 (so M fits in uint32_t) and e = 64 * 2^32 - M * R
// with 0 <= e < R. Writing d * M = q0 * 2^32 + rem (0 <= rem < 2^32), we get
//   (64 * d - q0 * R) * 2^32 = rem * R + d * e.
// Since RHS >= 0, q0 <= floor((64 * d) / R). Since rem < 2^32 and d, e < R < 2^31,
//   RHS < 2^32 * R + R^2 < 1.5 * 2^32 * R < 2 * 2^32 * R,
// so floor((64 * d) / R) - q0 is either 0 or 1. One compare (q0 + 1) * R <= 64 * d resolves it.
struct ObliqueFastBin {
    std::uint32_t range32 = 0U; // non-zero iff 64 < R < 2^31
    std::uint32_t mul32 = 0U;
    const FastDiv64* slow = nullptr;

    void init(const FastDiv64& div) noexcept {
        slow = &div;
        if (div.divisor > static_cast<std::uint64_t>(kObliqueBins) &&
            div.divisor < (std::uint64_t{1} << 31)) {
            range32 = static_cast<std::uint32_t>(div.divisor);
            mul32 = static_cast<std::uint32_t>((static_cast<std::uint64_t>(kObliqueBins) << 32U) /
                                               div.divisor);
        } else {
            range32 = 0U;
            mul32 = 0U;
        }
    }

    std::uint8_t bin_diff(std::uint32_t d) const noexcept {
        if (range32 != 0U) {
            assert(d < range32);
            std::uint32_t q =
                static_cast<std::uint32_t>((static_cast<std::uint64_t>(d) * mul32) >> 32U);
            q += static_cast<std::uint32_t>(static_cast<std::uint64_t>(q + 1U) * range32 <=
                                            (static_cast<std::uint64_t>(d) << 6U));
            assert(static_cast<std::uint64_t>(q) ==
                   (static_cast<std::uint64_t>(d) * kObliqueBins) / range32);
            return static_cast<std::uint8_t>(q);
        }
        return static_cast<std::uint8_t>(
            slow->div(static_cast<std::uint64_t>(d) * static_cast<std::uint64_t>(kObliqueBins)));
    }
};

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
inline uint32x4_t neon_bin4_u32(uint32x4_t vd, uint32x2_t vM_lo, uint32x4_t vM, uint32x2_t vR_lo,
                                uint32x4_t vR, uint32x4_t v1) noexcept {
    const uint64x2_t p_lo = vmull_u32(vget_low_u32(vd), vM_lo);
    const uint64x2_t p_hi = vmull_high_u32(vd, vM);
    const uint32x4_t vq = vshrn_high_n_u64(vshrn_n_u64(p_lo, 32), p_hi, 32);
    const uint32x4_t vq1 = vaddq_u32(vq, v1);
    const uint64x2_t lhs_lo = vmull_u32(vget_low_u32(vq1), vR_lo);
    const uint64x2_t lhs_hi = vmull_high_u32(vq1, vR);
    const uint64x2_t rhs_lo = vshlq_n_u64(vmovl_u32(vget_low_u32(vd)), 6);
    const uint64x2_t rhs_hi = vshlq_n_u64(vmovl_high_u32(vd), 6);
    const uint32x4_t corr =
        vcombine_u32(vmovn_u64(vcleq_u64(lhs_lo, rhs_lo)), vmovn_u64(vcleq_u64(lhs_hi, rhs_hi)));
    // vcleq yields 0xFFFFFFFF (-1) where (q+1)*R <= (d<<6), so vq - corr adds 1.
    return vsubq_u32(vq, corr);
}
#endif

struct SymSplitChoice {
    NodeKind kind = NodeKind::Leaf;
    double gain = -std::numeric_limits<double>::infinity();
    bool valid = false;
    AxisSplitCandidate axis;
    CatSplitCandidate cat;
    ObliqueSplitCandidate oblique;
    CtrSplitCandidate ctr;
    std::uint32_t ctr_id = 0;
};

// With lambda_l2 = 0 and min_sum_hessian_in_leaf = 0 nothing keeps a side of zero hessian (rows
// of the honest half B only, g = h = 0) out of the gain, where it gives 0 / 0 = NaN and drops the
// whole level candidate. In that setting such a side is empty, as with a hessian floor. Other
// settings are untouched (with a floor, the floor test below handles it).
inline bool sym_unregularized_empty_side(double hl, double hr, double hz, double lam,
                                         double min_h) noexcept {
    return lam <= 0.0 && min_h <= 0.0 && (hl <= 0.0 || hr <= hz);
}

inline bool eval_multi_leaf_gain(const double* gl_arr, const double* hl_arr,
                                 const std::int32_t* cl_arr, const double* leaf_g,
                                 const double* leaf_h, const std::int32_t* leaf_c,
                                 const double* parent_score, std::size_t n_leaves, double lam,
                                 double min_h, std::int32_t min_c, double min_gain,
                                 double& total_gain_out) noexcept {
    double total_gain = 0.0;
    bool any_split = false;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        const std::int32_t cl = cl_arr[l];
        const std::int32_t cr = leaf_c[l] - cl;
        if (cl <= 0 || cr <= 0) {
            continue;
        }
        if (cl < min_c || cr < min_c) {
            return false;
        }
        const double hl = hl_arr[l];
        const double hr = leaf_h[l] - hl;
        if (hl < min_h || hr < min_h) {
            // A side holding only zero-weight rows is empty, as cl <= 0 above (hr comes from a
            // subtraction, so "zero" allows for its rounding).
            if (hl <= 0.0 || hr <= 1e-12 * leaf_h[l]) {
                continue;
            }
            return false;
        }
        if (sym_unregularized_empty_side(hl, hr, 1e-12 * leaf_h[l], lam, min_h)) {
            continue;
        }
        const double gl = gl_arr[l];
        const double gr = leaf_g[l] - gl;
        total_gain += (gl * gl) / (hl + lam) + (gr * gr) / (hr + lam) - parent_score[l];
        any_split = true;
    }
    if (!any_split || !(total_gain > min_gain)) {
        return false;
    }
    total_gain_out = total_gain;
    return true;
}

// MITER_EXP_BRD=sparsebin: categorical columns with at most this many bins get the exact sandwich
// histogram (snd_build_qhist); the floor acts when exactly 2 of their levels are used.
inline constexpr std::size_t kSndMaxBins = 4U;

// MITER_EXP_BRD=sparsebin (BRD v2.1 F4a, the prototype's q_snd): the Huber-White sandwich of each
// (leaf, bin) unit, sum over its rows of (g_i - h_i mu_l)^2 with mu_l = G_l / H_l of the leaf (the
// no-split model), into qh[l * stride + bin].h (the Q histogram's free field; .g and .c are left
// alone). Rows in increasing t: thread-count independent.
inline void snd_build_qhist(const std::uint8_t* col, const std::uint32_t* rows, std::size_t n_root,
                            bool is_contiguous, const LeafId* leaf_ids, const float* g,
                            const float* h, const double* leaf_g, const double* leaf_h,
                            std::size_t n_leaves, std::size_t stride, HistBin* qh) noexcept {
    LeafBuf<double> mu(n_leaves);
    for (std::size_t l = 0; l < n_leaves; ++l) {
        mu[l] = (leaf_h[l] > 0.0) ? leaf_g[l] / leaf_h[l] : 0.0;
        for (std::size_t b = 0; b < stride; ++b) {
            qh[l * stride + b].h = 0.0;
        }
    }
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : rows[t];
        const std::size_t l = leaf_ids[t];
        const double e = static_cast<double>(g[t]) - static_cast<double>(h[t]) * mu[l];
        qh[l * stride + col[r]].h += e * e;
    }
}

// MITER_EXP_UGAIN: eval_multi_leaf_gain with the debiased child scores (G^2 - Q) / (H + lam).
// parent_score holds the parents' debiased scores (ugain_parent_scores).
inline bool eval_multi_leaf_gain_ug(
    const double* gl_arr, const double* hl_arr, const std::int32_t* cl_arr, const double* ql_arr,
    const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c, const double* leaf_q,
    const double* parent_score, std::size_t n_leaves, double lam, double min_h, std::int32_t min_c,
    double min_gain, double& total_gain_out, const UgNoise* pq = nullptr, double sh_r = 0.0,
    double sh_hcap = 0.0, const double* snd_l = nullptr, const double* snd_tot = nullptr) noexcept {
    // MITER_EXP_SMALLH: pq's sh_r, or (no pq: EBCAT's posterior Q) the caller's.
    if (pq != nullptr) {
        sh_r = pq->sh_r;
        sh_hcap = pq->sh_hcap;
    }
    double total_gain = 0.0;
    bool any_split = false;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        const std::int32_t cl = cl_arr[l];
        const std::int32_t cr = leaf_c[l] - cl;
        if (cl <= 0 || cr <= 0) {
            continue;
        }
        if (cl < min_c || cr < min_c) {
            return false;
        }
        const double hl = hl_arr[l];
        const double hr = leaf_h[l] - hl;
        if (hl < min_h || hr < min_h) {
            if (hl <= 0.0 || hr <= 1e-12 * leaf_h[l]) {
                continue;
            }
            return false;
        }
        // As eval_multi_leaf_gain (outside audit 2026-12-07, Bug 5: 0/0 = NaN dropped the level).
        if (sym_unregularized_empty_side(hl, hr, 1e-12 * leaf_h[l], lam, min_h)) {
            continue;
        }
        const double gl = gl_arr[l];
        const double gr = leaf_g[l] - gl;
        double ql = ug_child_q(pq, l, gl, hl, cl, ql_arr[l]);
        double qr = ug_child_q(pq, l, gr, hr, cr, leaf_q[l] - ql_arr[l]);
        if (snd_l != nullptr) {
            // MITER_EXP_BRD=sparsebin: the noise of a child's G is at least its Huber-White
            // sandwich, sum over its rows of (g_i - h_i mu)^2 with mu = G / H of the parent
            // (snd_build_qhist; snd_tot = the parent's, so the right child's = the rest).
            ql = std::max(ql, snd_l[l]);
            qr = std::max(qr, std::max(snd_tot[l] - snd_l[l], 0.0));
        }
        total_gain +=
            (gl * gl - ql) / ug_den(gl, hl, lam, sh_r, static_cast<double>(cl) * sh_hcap) +
            (gr * gr - qr) / ug_den(gr, hr, lam, sh_r, static_cast<double>(cr) * sh_hcap) -
            parent_score[l];
        any_split = true;
    }
    if (!any_split || !(total_gain > min_gain)) {
        return false;
    }
    total_gain_out = total_gain;
    return true;
}

// MITER_EXP_UGAIN: the parents' debiased scores (G^2 - Q) / (H + lam) (0 for empty leaves).
inline void ugain_parent_scores(const double* leaf_g, const double* leaf_h,
                                const std::int32_t* leaf_c, const double* leaf_q,
                                std::size_t n_leaves, double lam, double* out,
                                const UgNoise* pq = nullptr, double sh_r = 0.0,
                                double sh_hcap = 0.0) noexcept {
    if (pq != nullptr) {
        sh_r = pq->sh_r;
        sh_hcap = pq->sh_hcap;
    }
    for (std::size_t l = 0; l < n_leaves; ++l) {
        // MITER_EXP_UGAIN=pq: the parent's Q is H * its posterior phi (SMALLH: H~ * phi).
        const double hs =
            exp_noise::sec_h(leaf_g[l], leaf_h[l], sh_r, static_cast<double>(leaf_c[l]) * sh_hcap);
        // MITER_EXP_BRD=phi: H phi with the raw H (UgNoise::q_raw_h).
        const double q = (pq == nullptr) ? leaf_q[l] : (pq->q_raw_h ? leaf_h[l] : hs) * pq->phi[l];
        out[l] = (leaf_c[l] > 0 && (leaf_h[l] + lam) > 0.0)
                     ? (leaf_g[l] * leaf_g[l] - q) / (hs + lam)
                     : 0.0;
    }
}

// MITER_EXP_UGAIN: Q histogram of one feature column (.g = sum of g^2 per leaf and bin; h and c
// are left 0). Rows in increasing t.
inline void ugain_build_qhist(const std::uint8_t* col, const std::uint32_t* rows,
                              std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                              const float* g2, std::size_t n_leaves, std::size_t stride,
                              HistBin* qh, double us = 1.0) noexcept {
    std::memset(static_cast<void*>(qh), 0, n_leaves * stride * sizeof(HistBin));
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : rows[t];
        qh[static_cast<std::size_t>(leaf_ids[t]) * stride + col[r]].g +=
            static_cast<double>(g2[t]) * us;
    }
}

// MITER_EXP_UGAIN with histogram subtraction: the Q histograms of the small children only, one
// per pair p at [p * stride, (p + 1) * stride), from the small-row buffers
// (collect_small_pair_rows, row order). g^2 is formed in float from small_g, the same value ug_g2
// holds for that row. reconstruct_sym_hist_from_small then places them and sets each large child =
// parent - small.
inline void ugain_build_qhist_small(const std::uint8_t* col, const std::uint32_t* small_rows,
                                    const LeafId* small_pairs, const float* small_g,
                                    std::size_t n_small, std::size_t n_pairs, std::size_t stride,
                                    HistBin* qh, float sc = 1.0F, double us = 1.0) noexcept {
    std::memset(static_cast<void*>(qh), 0, n_pairs * stride * sizeof(HistBin));
    for (std::size_t s = 0; s < n_small; ++s) {
        const float gv = small_g[s] * sc;
        const float g2 = gv * gv;
        qh[static_cast<std::size_t>(small_pairs[s]) * stride + col[small_rows[s]]].g +=
            static_cast<double>(g2) * us;
    }
}

// Packed QBin -> HistBin for the leaves with rows (all when leaf_c is null): c = count field,
// g = gradient field * q_gs, h = hessian field * q_hs (the count with unit hessians). Exact:
// integer sums below 2^53 times powers of two, equal to the double kernels' sums of the dequantized
// gradients.
inline void qbins_to_hist(const QBin* __restrict q, HistBin* __restrict out, std::size_t n_leaves,
                          std::size_t stride, const std::int32_t* leaf_c,
                          const SymmetricWorkspace& sym) noexcept {
    const unsigned hs_bits = sym.q_hshift;
    const unsigned gs_bits = sym.q_gshift;
    const std::uint64_t cmask = (std::uint64_t{1} << hs_bits) - 1U;
    const std::uint64_t hmask = (std::uint64_t{1} << (gs_bits - hs_bits)) - 1U;
    const double gs = sym.q_gs;
    const double hs = sym.q_hs;
    const bool unit_h = sym.unit_h;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        if (leaf_c != nullptr && leaf_c[l] <= 0) {
            continue;
        }
        const QBin* src = q + l * stride;
        HistBin* dst = out + l * stride;
        for (std::size_t b = 0; b < stride; ++b) {
            const std::uint64_t w = src[b];
            const auto c = static_cast<std::int32_t>(w & cmask);
            const auto hq = static_cast<std::int64_t>((w >> hs_bits) & hmask);
            const std::int64_t gq = static_cast<std::int64_t>(w) >> gs_bits;
            dst[b].g = static_cast<double>(gq) * gs;
            dst[b].h = unit_h ? static_cast<double>(c) : static_cast<double>(hq) * hs;
            dst[b].c = c;
        }
    }
}

inline bool hist_cell_nz(const HistBin& hb) noexcept {
    return (hb.c != 0) | (hb.g != 0.0) | (hb.h != 0.0);
}

// Per-leaf split gain term: (gl^2 / (hl + lam) + gr^2 / (hr + lam)) - parent_score.
// Compiled with -ffp-contract=off, so 2-lane vdivq_f64 gives IEEE-754 bit-exact equality with
// scalar (gl * gl) / (hl + lam) + (gr * gr) / (hr + lam) - ps.
inline double sym_leaf_split_term(double gl, double hl, double gr, double hr, double ps,
                                  double lam) noexcept {
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
    const float64x2_t vg = vsetq_lane_f64(gr, vdupq_n_f64(gl), 1);
    const float64x2_t vh = vsetq_lane_f64(hr, vdupq_n_f64(hl), 1);
    const float64x2_t vlam = vdupq_n_f64(lam);
    const float64x2_t vq = vdivq_f64(vmulq_f64(vg, vg), vaddq_f64(vh, vlam));
    return (vgetq_lane_f64(vq, 0) + vgetq_lane_f64(vq, 1)) - ps;
#else
    return (gl * gl) / (hl + lam) + (gr * gr) / (hr + lam) - ps;
#endif
}

constexpr std::size_t kSymScanMaxBins = 258U;

// Hybrid leaf accumulation for zero-NaN leaves (single [0, T) when Dual=false; dual B:[0, T] +
// A:[0, T) when Dual=true). Leaf-outer order accumulates into totB[b]/totA[b] in increasing leaf
// index l = 0..n_leaves-1, matching eval_multi_leaf_gain's exact floating-point addition order.
// Empty bins (+0.0/+0.0/0) do not change IEEE-754 sums once c > 0 (g*g is insensitive to -0.0), so
// the sparse path skips empty cells while keeping bit-exactness, and the dense path (lc * 4 >= len)
// computes prefix sums sequentially before branch-free 2-lane NEON evaluation.
template <bool Dual>
inline void sym_accum_leaf_hybrid_no_nan(const HistBin* __restrict hp, std::size_t T, double lg,
                                         double lh, std::int32_t lc, double ps, double lam,
                                         double min_h, std::int32_t min_c, double* __restrict totB,
                                         std::uint8_t* __restrict badB,
                                         std::uint8_t* __restrict anyB,
                                         [[maybe_unused]] double* __restrict totA,
                                         [[maybe_unused]] std::uint8_t* __restrict badA,
                                         [[maybe_unused]] std::uint8_t* __restrict anyA) noexcept {
    if (lc <= 1) {
        return;
    }
    const std::size_t len = Dual ? (T + 1U) : T;
    if (len == 0U) {
        return;
    }
    const double hz = 1e-12 * lh;

    if (static_cast<std::size_t>(lc) * 4U >= len && len <= kSymScanMaxBins) {
        alignas(64) double G[kSymScanMaxBins];
        alignas(64) double H[kSymScanMaxBins];
        alignas(64) std::int32_t C[kSymScanMaxBins];
        double g = 0.0;
        double h = 0.0;
        std::int32_t c = 0;
        unsigned neg = 0U;
        for (std::size_t b = 0U; b < len; ++b) {
            const HistBin& hb = hp[b];
            neg |= static_cast<unsigned>(!(hb.h >= 0.0)) | static_cast<unsigned>(hb.c < 0);
            g += hb.g;
            h += hb.h;
            c += hb.c;
            G[b] = g;
            H[b] = h;
            C[b] = c;
        }
        // Only enter the branch-free path when counts and hessians are monotone non-negative and
        // every bin in [b0, b1) clears min_c and min_h (otherwise fall back to exact scalar
        // checks).
        if (neg == 0U) {
            std::size_t b0 = 0U;
            while (b0 < len && C[b0] <= 0) {
                ++b0;
            }
            std::size_t b1 = len;
            while (b1 > b0 && C[b1 - 1U] >= lc) {
                --b1;
            }
            if (b0 >= b1) {
                return;
            }
            const std::int32_t req_c = min_c > 1 ? min_c : 1;
            // H is non-decreasing, so no side in [b0, b1) is empty when the ends are not.
            if (C[b0] >= req_c && (lc - C[b1 - 1U]) >= req_c && H[b0] >= min_h &&
                (lh - H[b1 - 1U]) >= min_h &&
                !sym_unregularized_empty_side(H[b0], lh - H[b1 - 1U], hz, lam, min_h)) {
                const std::size_t b1A = Dual ? (b1 < T ? b1 : T) : b1;
                std::size_t b = b0;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
                const float64x2_t vlg = vdupq_n_f64(lg);
                const float64x2_t vlh = vdupq_n_f64(lh);
                const float64x2_t vlam = vdupq_n_f64(lam);
                const float64x2_t vps = vdupq_n_f64(ps);
                for (; b + 1U < b1A; b += 2U) {
                    const float64x2_t vgl = vld1q_f64(G + b);
                    const float64x2_t vhl = vld1q_f64(H + b);
                    const float64x2_t vgr = vsubq_f64(vlg, vgl);
                    const float64x2_t vhr = vsubq_f64(vlh, vhl);
                    const float64x2_t vql = vdivq_f64(vmulq_f64(vgl, vgl), vaddq_f64(vhl, vlam));
                    const float64x2_t vqr = vdivq_f64(vmulq_f64(vgr, vgr), vaddq_f64(vhr, vlam));
                    const float64x2_t vterm = vsubq_f64(vaddq_f64(vql, vqr), vps);
                    vst1q_f64(totB + b, vaddq_f64(vld1q_f64(totB + b), vterm));
                    anyB[b] = 1U;
                    anyB[b + 1U] = 1U;
                    if constexpr (Dual) {
                        vst1q_f64(totA + b, vaddq_f64(vld1q_f64(totA + b), vterm));
                        anyA[b] = 1U;
                        anyA[b + 1U] = 1U;
                    }
                }
#endif
                for (; b < b1A; ++b) {
                    const double gb = G[b];
                    const double hb = H[b];
                    const double term = sym_leaf_split_term(gb, hb, lg - gb, lh - hb, ps, lam);
                    totB[b] += term;
                    anyB[b] = 1U;
                    if constexpr (Dual) {
                        totA[b] += term;
                        anyA[b] = 1U;
                    }
                }
                if constexpr (Dual) {
                    for (; b < b1; ++b) {
                        const double gb = G[b];
                        const double hb = H[b];
                        const double term = sym_leaf_split_term(gb, hb, lg - gb, lh - hb, ps, lam);
                        totB[b] += term;
                        anyB[b] = 1U;
                    }
                }
                return;
            }
        }
    }

    std::size_t b = 0U;
    while (b < len && !hist_cell_nz(hp[b])) {
        ++b;
    }
    if (b >= len) {
        return;
    }
    double g = 0.0;
    double h = 0.0;
    std::int32_t c = 0;
    double cur_term = 0.0;
    std::uint8_t cur_state = 0U;
    for (; b < len; ++b) {
        const HistBin& hb = hp[b];
        if (hist_cell_nz(hb)) {
            g += hb.g;
            h += hb.h;
            c += hb.c;
            const std::int32_t cr = lc - c;
            if (cr <= 0) {
                break;
            }
            if (c <= 0) {
                cur_state = 0U;
            } else if (c < min_c || cr < min_c) {
                cur_state = 2U;
            } else {
                const double hr = lh - h;
                if (h < min_h || hr < min_h) {
                    cur_state = (h <= 0.0 || hr <= hz) ? 0U : 2U;
                } else if (sym_unregularized_empty_side(h, hr, hz, lam, min_h)) {
                    cur_state = 0U;
                } else {
                    const double gr = lg - g;
                    cur_term = sym_leaf_split_term(g, h, gr, hr, ps, lam);
                    cur_state = 1U;
                }
            }
        }
        if (cur_state == 1U) {
            totB[b] += cur_term;
            anyB[b] = 1U;
            if constexpr (Dual) {
                if (b < T) {
                    totA[b] += cur_term;
                    anyA[b] = 1U;
                }
            }
        } else if (cur_state == 2U) {
            badB[b] = 1U;
            if constexpr (Dual) {
                if (b < T) {
                    badA[b] = 1U;
                }
            }
        }
    }
}

// Dual pass for a leaf with non-zero NaN bin when check_nan is true: accumulates (g, h, c)
// starting from zero over [0, T) and adds nb last for Option A (matching gl_with_nan = gl + nb
// in IEEE-754 floating-point order).
inline void sym_accum_leaf_dual_with_nan(const HistBin* __restrict hp, const HistBin& nb,
                                         std::size_t T, double lg, double lh, std::int32_t lc,
                                         double ps, double lam, double min_h, std::int32_t min_c,
                                         double* __restrict totB, std::uint8_t* __restrict badB,
                                         std::uint8_t* __restrict anyB, double* __restrict totA,
                                         std::uint8_t* __restrict badA,
                                         std::uint8_t* __restrict anyA) noexcept {
    if (lc <= 1) {
        return;
    }
    const double hz = 1e-12 * lh;
    double g = 0.0;
    double h = 0.0;
    std::int32_t c = 0;
    double cur_termB = 0.0;
    double cur_termA = 0.0;
    std::uint8_t stateB = 0U;
    std::uint8_t stateA = 0U;
    bool ended = false;

    auto eval_state = [&](double gv, double hv, std::int32_t cv,
                          double& term_out) noexcept -> std::uint8_t {
        const std::int32_t cr = lc - cv;
        if (cv <= 0 || cr <= 0) {
            return 0U;
        }
        if (cv < min_c || cr < min_c) {
            return 2U;
        }
        const double hr = lh - hv;
        if (hv < min_h || hr < min_h) {
            return (hv <= 0.0 || hr <= hz) ? 0U : 2U;
        }
        if (sym_unregularized_empty_side(hv, hr, hz, lam, min_h)) {
            return 0U;
        }
        const double gr = lg - gv;
        term_out = sym_leaf_split_term(gv, hv, gr, hr, ps, lam);
        return 1U;
    };

    for (std::size_t b = 0U; b < T; ++b) {
        const HistBin& hb = hp[b];
        if (b == 0U || hist_cell_nz(hb)) {
            g += hb.g;
            h += hb.h;
            c += hb.c;
            if (lc - c <= 0) {
                ended = true;
                break;
            }
            stateB = eval_state(g, h, c, cur_termB);
            stateA = eval_state(g + nb.g, h + nb.h, c + nb.c, cur_termA);
        }
        if (stateB == 1U) {
            totB[b] += cur_termB;
            anyB[b] = 1U;
        } else if (stateB == 2U) {
            badB[b] = 1U;
        }
        if (stateA == 1U) {
            totA[b] += cur_termA;
            anyA[b] = 1U;
        } else if (stateA == 2U) {
            badA[b] = 1U;
        }
    }
    if (!ended) {
        const HistBin& hb = hp[T];
        if (T == 0U || hist_cell_nz(hb)) {
            g += hb.g;
            h += hb.h;
            c += hb.c;
            if (lc - c <= 0) {
                return;
            }
            stateB = eval_state(g, h, c, cur_termB);
        }
        if (stateB == 1U) {
            totB[T] += cur_termB;
            anyB[T] = 1U;
        } else if (stateB == 2U) {
            badB[T] = 1U;
        }
    }
}

// MITER_EXP_UGAIN: one leaf's terms with the debiased child scores, plain scalar code with the
// same states as sym_accum_leaf_hybrid_no_nan / sym_accum_leaf_dual_with_nan (B: NaN rows right,
// positions [0, T) or, with check_nan, [0, T]; A: NaN rows left, positions [0, T)). qp is the
// leaf's Q histogram (.g = sum of g^2), lq the leaf's Q, ps its debiased parent score.
// Speed (brd-speed, bit-identical to the plain per-bin evaluation): a bin with no rows (all of
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
// Exact 2-lane NEON translation of detm::log1p_det for finite x >= 0 (portable scalar fallback below).
inline float64x2_t log1p_det_x2(float64x2_t x) noexcept {
    // u = 1 + x; normalize u = m * 2^k with m in [sqrt(0.5), sqrt(2))
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t u = vaddq_f64(one, x);
    // Extract IEEE-754 exponent and mantissa bits.
    const uint64x2_t ui = vreinterpretq_u64_f64(u);
    const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0000000000000ULL);
    const uint64x2_t mant_mask = vdupq_n_u64(0x000FFFFFFFFFFFFFULL);
    const uint64x2_t exp_one = vdupq_n_u64(0x3FF0000000000000ULL);
    const int64x2_t k0 = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(ui, 52)), vdupq_n_s64(1023));
    float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(ui, mant_mask), exp_one));
    // If m >= sqrt(2), divide m by 2 and add 1 to k.
    const uint64x2_t big = vcgeq_f64(m, vdupq_n_f64(1.41421356237309504880));
    m = vbslq_f64(big, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    const int64x2_t k = vaddq_s64(k0, vbslq_s64(big, vdupq_n_s64(1), vdupq_n_s64(0)));
    // log(m) = 2 * s * (1 + s^2/3 + s^4/5 + ... + s^22/23) with s = (m - 1) / (m + 1)
    const float64x2_t s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    const float64x2_t s2 = vmulq_f64(s, s);
    const float64x2_t s4 = vmulq_f64(s2, s2);
    const float64x2_t p01 = vfmaq_f64(vdupq_n_f64(1.0), s2, vdupq_n_f64(1.0 / 3.0));
    const float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), s2, vdupq_n_f64(1.0 / 7.0));
    const float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), s2, vdupq_n_f64(1.0 / 11.0));
    const float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), s2, vdupq_n_f64(1.0 / 15.0));
    const float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), s2, vdupq_n_f64(1.0 / 19.0));
    const float64x2_t pab = vfmaq_f64(vdupq_n_f64(1.0 / 21.0), s2, vdupq_n_f64(1.0 / 23.0));
    const float64x2_t q0 = vfmaq_f64(p01, s4, p23);
    const float64x2_t q1 = vfmaq_f64(p45, s4, p67);
    const float64x2_t q2 = vfmaq_f64(p89, s4, pab);
    const float64x2_t s8 = vmulq_f64(s4, s4);
    const float64x2_t poly = vfmaq_f64(vfmaq_f64(q0, s8, q1), vmulq_f64(s8, s8), q2);
    const float64x2_t log_m = vmulq_f64(vaddq_f64(s, s), poly);
    const float64x2_t corr = vdivq_f64(vsubq_f64(x, vsubq_f64(u, one)), u);
    const float64x2_t ln2 = vdupq_n_f64(0.69314718055994530942);
    // Avoid unused warning for exp_mask.
    (void)exp_mask;
    return vaddq_f64(vfmaq_f64(log_m, vcvtq_f64_s64(k), ln2), corr);
}

inline void sec_h_pair_neon(double gl, double hl, double capl, double gr, double hr, double capr,
                            double sh_r, double& sl_out, double& sr_out) noexcept {
    const float64x2_t gv = {std::fabs(gl), std::fabs(gr)};
    const float64x2_t hv = {hl, hr};
    const float64x2_t r_g = vmulq_f64(vdupq_n_f64(sh_r), gv);
    const float64x2_t xv = vdivq_f64(r_g, hv);
    float64x2_t sv;
    if (exp_fast::cfg().f32hist &&
        std::max(vgetq_lane_f64(xv, 0), vgetq_lane_f64(xv, 1)) <= 1.0) {
        // Pade [2/2] rational approximation for x / log1p(x) on [0, 1]:
        //   (1 + 1.2 x + 0.3 x^2) / (1 + 0.7 x + x^2 / 30), max rel error < 0.027%.
        const float64x2_t one = vdupq_n_f64(1.0);
        const float64x2_t num = vfmaq_f64(one, xv, vfmaq_f64(vdupq_n_f64(1.2), xv, vdupq_n_f64(0.3)));
        const float64x2_t den =
            vfmaq_f64(one, xv, vfmaq_f64(vdupq_n_f64(0.7), xv, vdupq_n_f64(1.0 / 30.0)));
        sv = vmulq_f64(hv, vdivq_f64(num, den));
        const uint64x2_t nz = vcgtq_f64(xv, vdupq_n_f64(0.0));
        sv = vbslq_f64(nz, sv, hv);
    } else {
        const float64x2_t lg = log1p_det_x2(xv);
        sv = vdivq_f64(r_g, lg);
        const uint64x2_t nz = vcgtq_f64(xv, vdupq_n_f64(0.0));
        sv = vbslq_f64(nz, sv, hv);
    }
    const float64x2_t capv = {capl, capr};
    const uint64x2_t over = vcgeq_f64(sv, capv);
    const float64x2_t capped = vmaxq_f64(capv, hv);
    sv = vbslq_f64(over, capped, sv);
    sl_out = vgetq_lane_f64(sv, 0);
    sr_out = vgetq_lane_f64(sv, 1);
}
#endif

// Specialized fast leaf scan for Binary/MCR6 (ug_skip_q == true, q_raw_h == true, !welch, sh_r > 0)
// templated on BinT (HistBin or SymmetricWorkspace::HistBinF32).
template <typename BinT>
inline void sym_accum_leaf_ugain_skipq_fast_t(const BinT* __restrict hp, std::size_t T,
                                              bool check_nan, std::size_t nan_bin, double lg,
                                              double lh, std::int32_t lc, double ps, double lam,
                                              double min_h, std::int32_t min_c,
                                              double* __restrict totB,
                                              std::uint8_t* __restrict badB,
                                              std::uint8_t* __restrict anyB,
                                              double* __restrict totA,
                                              std::uint8_t* __restrict badA,
                                              std::uint8_t* __restrict anyA, double phi_l,
                                              double sh_r, double sh_hc) noexcept {
    if (lc <= 1) {
        return;
    }
    const double hz = 1e-12 * lh;
    const BinT nb = check_nan ? hp[nan_bin] : BinT{};
    const bool nan_live = check_nan && (nb.g != 0 || nb.h != 0 || nb.c != 0);
    auto eval_state = [&](double gv, double hv, std::int32_t cv,
                          double& term_out) noexcept -> std::uint8_t {
        const std::int32_t cr = lc - cv;
        if (cv <= 0 || cr <= 0) {
            return 0U;
        }
        if (cv < min_c || cr < min_c) {
            return 2U;
        }
        const double hr = lh - hv;
        if (hv < min_h || hr < min_h) {
            return (hv <= 0.0 || hr <= hz) ? 0U : 2U;
        }
        if (sym_unregularized_empty_side(hv, hr, hz, lam, min_h)) {
            return 0U;
        }
        const double gr = lg - gv;
        double sl = hv;
        double sr = hr;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
        if (sh_hc > 0.0 && gv != 0.0 && gr != 0.0 && std::isfinite(gv) && std::isfinite(gr)) {
            sec_h_pair_neon(gv, hv, static_cast<double>(cv) * sh_hc, gr, hr,
                            static_cast<double>(cr) * sh_hc, sh_r, sl, sr);
        } else
#elif defined(MITER_SIMD_SSE2)
        if (sh_hc > 0.0 && gv != 0.0 && gr != 0.0 && std::isfinite(gv) && std::isfinite(gr)) {
            simd_math::sec_h_pair_sse2(gv, hv, static_cast<double>(cv) * sh_hc, gr, hr,
                                       static_cast<double>(cr) * sh_hc, sh_r,
                                       exp_fast::cfg().f32hist, sl, sr);
        } else
#endif
        {
            sl = exp_noise::sec_h(gv, hv, sh_r, static_cast<double>(cv) * sh_hc);
            sr = exp_noise::sec_h(gr, hr, sh_r, static_cast<double>(cr) * sh_hc);
        }
        term_out = (gv * gv - hv * phi_l) / (sl + lam) + (gr * gr - hr * phi_l) / (sr + lam) - ps;
        return 1U;
    };
    auto put = [](std::uint8_t st, double term, double* tot, std::uint8_t* bad, std::uint8_t* any,
                  std::size_t b) noexcept {
        if (st == 1U) {
            tot[b] += term;
            any[b] = 1U;
        } else if (st == 2U) {
            bad[b] = 1U;
        }
    };
    double g = 0.0;
    double h = 0.0;
    std::int32_t c = 0;
    double termB = 0.0;
    double termA = 0.0;
    std::uint8_t stB = 0U;
    std::uint8_t stA = 0U;
    bool have = false;
    std::size_t b = 0U;
    if (exp_fast::cfg().light && !nan_live) {
        while (b < T && hp[b].c == 0 && hp[b].g == 0 && hp[b].h == 0) {
            ++b;
        }
    }
    for (; b < T; ++b) {
        const BinT& hb = hp[b];
        if (!have || hb.g != 0 || hb.h != 0 || hb.c != 0) {
            g += static_cast<double>(hb.g);
            h += static_cast<double>(hb.h);
            c += hb.c;
            if (lc - c <= 0) {
                return;
            }
            stB = eval_state(g, h, c, termB);
            if (nan_live) {
                stA = eval_state(g + static_cast<double>(nb.g), h + static_cast<double>(nb.h),
                                 c + nb.c, termA);
            } else {
                stA = stB;
                termA = termB;
            }
            have = true;
        }
        put(stB, termB, totB, badB, anyB, b);
        if (check_nan) {
            put(stA, termA, totA, badA, anyA, b);
        }
    }
    if (check_nan) {
        const BinT& hb = hp[T];
        if (!have || hb.g != 0 || hb.h != 0 || hb.c != 0) {
            g += static_cast<double>(hb.g);
            h += static_cast<double>(hb.h);
            c += hb.c;
            if (lc - c <= 0) {
                return;
            }
            stB = eval_state(g, h, c, termB);
        }
        put(stB, termB, totB, badB, anyB, T);
    }
}

inline void sym_accum_leaf_ugain_skipq_fast(const HistBin* __restrict hp, std::size_t T,
                                            bool check_nan, std::size_t nan_bin, double lg,
                                            double lh, std::int32_t lc, double ps, double lam,
                                            double min_h, std::int32_t min_c, double* __restrict totB,
                                            std::uint8_t* __restrict badB,
                                            std::uint8_t* __restrict anyB, double* __restrict totA,
                                            std::uint8_t* __restrict badA,
                                            std::uint8_t* __restrict anyA, double phi_l,
                                            double sh_r, double sh_hc) noexcept {
    sym_accum_leaf_ugain_skipq_fast_t<HistBin>(hp, T, check_nan, nan_bin, lg, lh, lc, ps, lam,
                                               min_h, min_c, totB, badB, anyB, totA, badA, anyA,
                                               phi_l, sh_r, sh_hc);
}

// Fast leaf scan for fused regression Q (hp[b].h holds sum g^2, true hessian = double(hp[b].c)).
template <typename BinT>
inline void sym_accum_leaf_ugain_regq_t(const BinT* __restrict hp, std::size_t T, bool check_nan,
                                        std::size_t nan_bin, double lg, double lh, std::int32_t lc,
                                        double lq, double ps, double lam, double min_h,
                                        std::int32_t min_c, double* __restrict totB,
                                        std::uint8_t* __restrict badB,
                                        std::uint8_t* __restrict anyB, double* __restrict totA,
                                        std::uint8_t* __restrict badA,
                                        std::uint8_t* __restrict anyA, const UgNoise* pq,
                                        std::size_t leaf) noexcept {
    if (lc <= 1) {
        return;
    }
    const double hz = 1e-12 * lh;
    const BinT nb = check_nan ? hp[nan_bin] : BinT{};
    const double nq = check_nan ? static_cast<double>(nb.h) : 0.0;
    const double nh = check_nan ? static_cast<double>(nb.c) : 0.0;
    const bool has_pq = pq != nullptr;
    const bool welch = has_pq && pq->welch;
    const double phi_l = (has_pq && pq->phi != nullptr) ? pq->phi[leaf] : 0.0;
    const double d0 = has_pq ? pq->d0 : 0.0;
    const double mu_l = (welch && pq->mu != nullptr) ? pq->mu[leaf] : 0.0;
    auto child_q = [&](double gv, double hv, std::int32_t cv, double qv) noexcept -> double {
        if (!has_pq) {
            return qv;
        }
        const double cd = static_cast<double>(cv);
        const double qm = exp_noise::child_q(phi_l, d0, gv, hv, cd, qv);
        return welch ? std::max(qm, exp_brd::welch_floor_q(gv, hv, cd, qv, mu_l)) : qm;
    };
    auto eval_state = [&](double gv, double hv, std::int32_t cv, double qv,
                          double& term_out) noexcept -> std::uint8_t {
        const std::int32_t cr = lc - cv;
        if (cv <= 0 || cr <= 0) {
            return 0U;
        }
        if (cv < min_c || cr < min_c) {
            return 2U;
        }
        const double hr = lh - hv;
        if (hv < min_h || hr < min_h) {
            return (hv <= 0.0 || hr <= hz) ? 0U : 2U;
        }
        if (sym_unregularized_empty_side(hv, hr, hz, lam, min_h)) {
            return 0U;
        }
        const double gr = lg - gv;
        const double qv2 = child_q(gv, hv, cv, qv);
        const double qr = child_q(gr, hr, cr, lq - qv);
        term_out = (gv * gv - qv2) / (hv + lam) + (gr * gr - qr) / (hr + lam) - ps;
        return 1U;
    };
    auto put = [](std::uint8_t st, double term, double* tot, std::uint8_t* bad, std::uint8_t* any,
                  std::size_t b) noexcept {
        if (st == 1U) {
            tot[b] += term;
            any[b] = 1U;
        } else if (st == 2U) {
            bad[b] = 1U;
        }
    };
    const bool nan_live = check_nan && (nb.g != 0 || nb.h != 0 || nb.c != 0);
    double g = 0.0;
    double q = 0.0;
    std::int32_t c = 0;
    double termB = 0.0;
    double termA = 0.0;
    std::uint8_t stB = 0U;
    std::uint8_t stA = 0U;
    bool have = false;
    std::size_t b = 0U;
    if (exp_fast::cfg().light && !nan_live) {
        while (b < T && hp[b].c == 0 && hp[b].g == 0 && hp[b].h == 0) {
            ++b;
        }
    }
    for (; b < T; ++b) {
        const BinT& hb = hp[b];
        if (!have || hb.g != 0 || hb.h != 0 || hb.c != 0) {
            g += static_cast<double>(hb.g);
            q += static_cast<double>(hb.h);
            c += hb.c;
            if (lc - c <= 0) {
                return;
            }
            const double h = static_cast<double>(c);
            stB = eval_state(g, h, c, q, termB);
            if (nan_live) {
                stA = eval_state(g + static_cast<double>(nb.g), h + nh, c + nb.c, q + nq, termA);
            } else {
                stA = stB;
                termA = termB;
            }
            have = true;
        }
        put(stB, termB, totB, badB, anyB, b);
        if (check_nan) {
            put(stA, termA, totA, badA, anyA, b);
        }
    }
    if (check_nan) {
        const BinT& hb = hp[T];
        if (!have || hb.g != 0 || hb.h != 0 || hb.c != 0) {
            g += static_cast<double>(hb.g);
            q += static_cast<double>(hb.h);
            c += hb.c;
            if (lc - c <= 0) {
                return;
            }
            stB = eval_state(g, static_cast<double>(c), c, q, termB);
        }
        put(stB, termB, totB, badB, anyB, T);
    }
}

inline void sym_accum_leaf_ugain_regq(const HistBin* __restrict hp, std::size_t T, bool check_nan,
                                      std::size_t nan_bin, double lg, double lh, std::int32_t lc,
                                      double lq, double ps, double lam, double min_h,
                                      std::int32_t min_c, double* __restrict totB,
                                      std::uint8_t* __restrict badB, std::uint8_t* __restrict anyB,
                                      double* __restrict totA, std::uint8_t* __restrict badA,
                                      std::uint8_t* __restrict anyA, const UgNoise* pq,
                                      std::size_t leaf) noexcept {
    sym_accum_leaf_ugain_regq_t<HistBin>(hp, T, check_nan, nan_bin, lg, lh, lc, lq, ps, lam, min_h,
                                         min_c, totB, badB, anyB, totA, badA, anyA, pq, leaf);
}

// g, h, c and Q zero) leaves the prefix sums unchanged, so its states and terms are the previous
// bin's and are not evaluated again; a leaf with an empty NaN bin has A = B (the NaN-left sums
// equal the NaN-right ones); each side's secant information sec_h is computed once and shared by
// its pooled Q and its denominator; the leaf's noise-model fields are read once.
inline void sym_accum_leaf_ugain(const HistBin* __restrict hp, const HistBin* __restrict qp,
                                 std::size_t T, bool check_nan, std::size_t nan_bin, double lg,
                                 double lh, std::int32_t lc, double lq, double ps, double lam,
                                 double min_h, std::int32_t min_c, double* __restrict totB,
                                 std::uint8_t* __restrict badB, std::uint8_t* __restrict anyB,
                                 double* __restrict totA, std::uint8_t* __restrict badA,
                                 std::uint8_t* __restrict anyA, const UgNoise* pq = nullptr,
                                 std::size_t leaf = 0U) noexcept {
    if (exp_fast::cfg().axisfast && qp == nullptr && pq != nullptr && !pq->welch && pq->q_raw_h &&
        pq->phi != nullptr && pq->sh_r > 0.0) {
        sym_accum_leaf_ugain_skipq_fast(hp, T, check_nan, nan_bin, lg, lh, lc, ps, lam, min_h,
                                        min_c, totB, badB, anyB, totA, badA, anyA, pq->phi[leaf],
                                        pq->sh_r, pq->sh_hcap);
        return;
    }
    const double sh_r = (pq != nullptr) ? pq->sh_r : 0.0;
    const double sh_hc = (pq != nullptr) ? pq->sh_hcap : 0.0;
    if (lc <= 1) {
        return;
    }
    const double hz = 1e-12 * lh;
    // qp == nullptr (SymmetricWorkspace::ug_skip_q): every Q is 0; only pq's child_q reads Q and
    // with d0 = inf it does not.
    const bool has_qp = qp != nullptr;
    const HistBin nb = check_nan ? hp[nan_bin] : HistBin{};
    const double nq = (check_nan && has_qp) ? qp[nan_bin].g : 0.0;
    // ug_child_q with this leaf's fields hoisted; s = sec_h(g, h, sh_r, c sh_hc) of the side.
    const bool has_pq = pq != nullptr;
    const bool welch = has_pq && pq->welch;
    const bool raw_h = has_pq && pq->q_raw_h;
    const double phi_l = (has_pq && pq->phi != nullptr) ? pq->phi[leaf] : 0.0;
    const double d0 = has_pq ? pq->d0 : 0.0;
    const double mu_l = (welch && pq->mu != nullptr) ? pq->mu[leaf] : 0.0;
    auto child_q = [&](double gv, double hv, std::int32_t cv, double qv,
                       double s) noexcept -> double {
        if (!has_pq) {
            return qv;
        }
        const double cd = static_cast<double>(cv);
        const double qm = exp_noise::child_q(phi_l, d0, gv, raw_h ? hv : s, cd, qv);
        return welch ? std::max(qm, exp_brd::welch_floor_q(gv, hv, cd, qv, mu_l)) : qm;
    };
    auto eval_state = [&](double gv, double hv, std::int32_t cv, double qv,
                          double& term_out) noexcept -> std::uint8_t {
        const std::int32_t cr = lc - cv;
        if (cv <= 0 || cr <= 0) {
            return 0U;
        }
        if (cv < min_c || cr < min_c) {
            return 2U;
        }
        const double hr = lh - hv;
        if (hv < min_h || hr < min_h) {
            return (hv <= 0.0 || hr <= hz) ? 0U : 2U;
        }
        if (sym_unregularized_empty_side(hv, hr, hz, lam, min_h)) {
            return 0U; // as the plain scorers (outside audit 2026-12-07, Bug 5)
        }
        const double gr = lg - gv;
        const double sl = exp_noise::sec_h(gv, hv, sh_r, static_cast<double>(cv) * sh_hc);
        const double sr = exp_noise::sec_h(gr, hr, sh_r, static_cast<double>(cr) * sh_hc);
        const double qv2 = child_q(gv, hv, cv, qv, sl);
        const double qr = child_q(gr, hr, cr, lq - qv, sr);
        term_out = (gv * gv - qv2) / (sl + lam) + (gr * gr - qr) / (sr + lam) - ps;
        return 1U;
    };
    auto put = [](std::uint8_t st, double term, double* tot, std::uint8_t* bad, std::uint8_t* any,
                  std::size_t b) noexcept {
        if (st == 1U) {
            tot[b] += term;
            any[b] = 1U;
        } else if (st == 2U) {
            bad[b] = 1U;
        }
    };
    // NaN-left sums differ from the NaN-right ones only when the NaN bin holds something.
    const bool nan_live = check_nan && (hist_cell_nz(nb) || nq != 0.0);
    double g = 0.0;
    double h = 0.0;
    double q = 0.0;
    std::int32_t c = 0;
    double termB = 0.0;
    double termA = 0.0;
    std::uint8_t stB = 0U;
    std::uint8_t stA = 0U;
    bool have = false; // states hold the current prefix
    for (std::size_t b = 0U; b < T; ++b) {
        const HistBin& hb = hp[b];
        const double qb = has_qp ? qp[b].g : 0.0;
        if (!have || hist_cell_nz(hb) || qb != 0.0) {
            g += hb.g;
            h += hb.h;
            c += hb.c;
            q += qb;
            if (lc - c <= 0) {
                return;
            }
            stB = eval_state(g, h, c, q, termB);
            if (nan_live) {
                stA = eval_state(g + nb.g, h + nb.h, c + nb.c, q + nq, termA);
            } else {
                stA = stB;
                termA = termB;
            }
            have = true;
        }
        put(stB, termB, totB, badB, anyB, b);
        if (check_nan) {
            put(stA, termA, totA, badA, anyA, b);
        }
    }
    if (check_nan) {
        const HistBin& hb = hp[T];
        const double qb = has_qp ? qp[T].g : 0.0;
        if (!have || hist_cell_nz(hb) || qb != 0.0) {
            g += hb.g;
            h += hb.h;
            c += hb.c;
            q += qb;
            if (lc - c <= 0) {
                return;
            }
            stB = eval_state(g, h, c, q, termB);
        }
        put(stB, termB, totB, badB, anyB, T);
    }
}

struct SymScanAccum {
    static constexpr std::size_t kMaxBins = kSymScanMaxBins;
    double totB[kMaxBins];
    std::uint8_t badB[kMaxBins];
    std::uint8_t anyB[kMaxBins];
    double totA[kMaxBins];
    std::uint8_t badA[kMaxBins];
    std::uint8_t anyA[kMaxBins];

    void run_f32(const SymmetricWorkspace::HistBinF32* fh, std::size_t stride, std::size_t n_leaves,
                 std::size_t T, std::size_t nan_bin, bool check_nan, const double* leaf_g,
                 const double* leaf_h, const std::int32_t* leaf_c, const double* parent_score,
                 double lam, double min_h, std::int32_t min_c, const double* leaf_q,
                 const UgNoise* pq, bool regq) noexcept {
        const std::size_t nB = check_nan ? (T + 1U) : T;
        std::memset(static_cast<void*>(totB), 0, nB * sizeof(double));
        std::memset(static_cast<void*>(badB), 0, nB);
        std::memset(static_cast<void*>(anyB), 0, nB);
        if (check_nan) {
            std::memset(static_cast<void*>(totA), 0, T * sizeof(double));
            std::memset(static_cast<void*>(badA), 0, T);
            std::memset(static_cast<void*>(anyA), 0, T);
        }
        if (regq) {
            for (std::size_t l = 0; l < n_leaves; ++l) {
                sym_accum_leaf_ugain_regq_t<SymmetricWorkspace::HistBinF32>(
                    fh + l * stride, T, check_nan, nan_bin, leaf_g[l], leaf_h[l], leaf_c[l],
                    leaf_q[l], parent_score[l], lam, min_h, min_c, totB, badB, anyB, totA, badA,
                    anyA, pq, l);
            }
            return;
        }
        for (std::size_t l = 0; l < n_leaves; ++l) {
            sym_accum_leaf_ugain_skipq_fast_t<SymmetricWorkspace::HistBinF32>(
                fh + l * stride, T, check_nan, nan_bin, leaf_g[l], leaf_h[l], leaf_c[l],
                parent_score[l], lam, min_h, min_c, totB, badB, anyB, totA, badA, anyA,
                pq->phi[l], pq->sh_r, pq->sh_hcap);
        }
    }

    void run(const HistBin* fh, std::size_t stride, std::size_t n_leaves, std::size_t T,
             std::size_t nan_bin, bool check_nan, const double* leaf_g, const double* leaf_h,
             const std::int32_t* leaf_c, const double* parent_score, double lam, double min_h,
             std::int32_t min_c, const HistBin* qh = nullptr, const double* leaf_q = nullptr,
             const UgNoise* pq = nullptr, bool regq = false) noexcept {
        const std::size_t nB = check_nan ? (T + 1U) : T;
        std::memset(static_cast<void*>(totB), 0, nB * sizeof(double));
        std::memset(static_cast<void*>(badB), 0, nB);
        std::memset(static_cast<void*>(anyB), 0, nB);
        if (check_nan) {
            std::memset(static_cast<void*>(totA), 0, T * sizeof(double));
            std::memset(static_cast<void*>(badA), 0, T);
            std::memset(static_cast<void*>(anyA), 0, T);
        }
        if (regq) {
            for (std::size_t l = 0; l < n_leaves; ++l) {
                sym_accum_leaf_ugain_regq(fh + l * stride, T, check_nan, nan_bin, leaf_g[l],
                                          leaf_h[l], leaf_c[l], leaf_q[l], parent_score[l], lam,
                                          min_h, min_c, totB, badB, anyB, totA, badA, anyA, pq, l);
            }
            return;
        }
        if (qh != nullptr || pq != nullptr) {
            // MITER_EXP_UGAIN: parent_score holds the debiased parent scores. qh == nullptr with
            // pq: the Q histograms were not built (SymmetricWorkspace::ug_skip_q).
            for (std::size_t l = 0; l < n_leaves; ++l) {
                sym_accum_leaf_ugain(fh + l * stride, (qh != nullptr) ? qh + l * stride : nullptr,
                                     T, check_nan, nan_bin,
                                     leaf_g[l], leaf_h[l], leaf_c[l], leaf_q[l], parent_score[l],
                                     lam, min_h, min_c, totB, badB, anyB, totA, badA, anyA, pq, l);
            }
            return;
        }
        for (std::size_t l = 0; l < n_leaves; ++l) {
            const HistBin* hp = fh + l * stride;
            if (!check_nan) {
                sym_accum_leaf_hybrid_no_nan<false>(hp, T, leaf_g[l], leaf_h[l], leaf_c[l],
                                                    parent_score[l], lam, min_h, min_c, totB, badB,
                                                    anyB, nullptr, nullptr, nullptr);
            } else {
                const HistBin& nb = hp[nan_bin];
                if (!hist_cell_nz(nb)) {
                    sym_accum_leaf_hybrid_no_nan<true>(hp, T, leaf_g[l], leaf_h[l], leaf_c[l],
                                                       parent_score[l], lam, min_h, min_c, totB,
                                                       badB, anyB, totA, badA, anyA);
                } else {
                    sym_accum_leaf_dual_with_nan(hp, nb, T, leaf_g[l], leaf_h[l], leaf_c[l],
                                                 parent_score[l], lam, min_h, min_c, totB, badB,
                                                 anyB, totA, badA, anyA);
                }
            }
        }
    }
};

void add_unique_ctr_proj(std::vector<CtrProjection>& used, const CtrProjection& proj);

CtrSplitCandidate
find_sym_ctr_split(const Dataset& ds, const std::vector<std::uint32_t>& active_cat,
                   const std::vector<CtrProjection>& used_projs, const LeafId* leaf_ids,
                   const std::uint32_t* rows, std::size_t n_root, bool is_contiguous,
                   std::size_t n_leaves, const float* g_seq, const float* h_seq,
                   const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
                   const double* parent_score, double lam, double min_h, std::int32_t min_c,
                   double min_gain, const Params& params, std::size_t tree_index, std::size_t depth,
                   std::size_t depth_limit, std::size_t n_small, const std::uint8_t* small_bit,
                   int n_threads, SymmetricWorkspace& sym, const CtrGrowContext& ctr_ctx);

inline bool any_empty_leaf(const std::int32_t* leaf_c, std::size_t n_leaves) noexcept {
    if (leaf_c == nullptr) {
        return false;
    }
    for (std::size_t l = 0; l < n_leaves; ++l) {
        if (leaf_c[l] == 0) {
            return true;
        }
    }
    return false;
}

inline void zero_active_leaves(HistBin* dst, std::size_t n_leaves, std::size_t stride,
                               const std::int32_t* leaf_c) noexcept {
    if (!any_empty_leaf(leaf_c, n_leaves)) {
        std::memset(static_cast<void*>(dst), 0, n_leaves * stride * sizeof(HistBin));
        return;
    }
    for (std::size_t l = 0; l < n_leaves; ++l) {
        if (leaf_c[l] > 0) {
            std::memset(static_cast<void*>(dst + l * stride), 0, stride * sizeof(HistBin));
        }
    }
}

/// Level histogram of n_pairs * 2 leaves from the small children's (first n_pairs * stride entries
/// of hist_f) and the previous level's (prev_f): large = parent - small, written in place.
void reconstruct_sym_hist_from_small(HistBin* hist_f, const HistBin* prev_f,
                                     const std::uint8_t* small_bit, std::size_t n_pairs,
                                     std::size_t stride,
                                     const std::int32_t* leaf_c = nullptr) noexcept;

AxisSplitCandidate scan_sym_axis_feature_f32(
    const Dataset& ds, std::uint32_t f, std::uint16_t nb, bool has_nan, std::size_t n_leaves,
    const SymmetricWorkspace::HistBinF32* fh, const double* leaf_g, const double* leaf_h,
    const std::int32_t* leaf_c, const double* parent_score, double total_h, double lam,
    double min_h, std::int32_t min_c, double min_gain, const Params& params, std::size_t tree_index,
    int level, double gain_floor, const double* leaf_q, const UgNoise* pq, bool regq) noexcept;

AxisSplitCandidate scan_sym_axis_feature(
    const Dataset& ds, std::uint32_t f, std::uint16_t nb, bool has_nan, std::size_t n_leaves,
    const HistBin* fh, const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
    const double* parent_score, double total_h, double lam, double min_h, std::int32_t min_c,
    double min_gain, const Params& params, std::size_t tree_index, int level,
    double gain_floor = -std::numeric_limits<double>::infinity(), const HistBin* qh = nullptr,
    const double* leaf_q = nullptr, const UgNoise* pq = nullptr, bool regq = false) noexcept;

CatSplitCandidate scan_sym_cat_feature(std::uint32_t f, std::uint16_t nb, std::size_t n_leaves,
                                       const HistBin* fh, const double* leaf_g,
                                       const double* leaf_h, const std::int32_t* leaf_c,
                                       double total_h, double lam, double min_h, std::int32_t min_c,
                                       double min_gain, const Params& params,
                                       const HistBin* qh = nullptr, const double* leaf_q = nullptr,
                                       double ebcat_v = -1.0, const UgNoise* pq = nullptr,
                                       bool eb_own_prior = false, std::size_t mc_k = 1U) noexcept;

std::size_t collect_small_pair_rows(const LeafId* leaf_ids, const std::uint32_t* rows,
                                    std::size_t n_root, bool is_contiguous, const float* g_seq,
                                    const float* h_seq, const std::int32_t* leaf_c,
                                    std::size_t n_leaves, int n_threads, SymmetricWorkspace& sym,
                                    std::uint8_t* small_bit_out) noexcept;

void build_sym_feature_hist(const std::uint8_t* col, const std::uint32_t* rows, std::size_t n_root,
                            bool is_contiguous, const LeafId* leaf_ids, const float* g_seq,
                            const float* h_seq, std::size_t d, std::size_t depth_limit,
                            std::size_t n_leaves, std::size_t stride, bool allow_wave,
                            int n_threads, std::size_t n_small, const std::uint8_t* small_bit,
                            SymmetricWorkspace& sym, HistBin* hist_f, HistBin* prev_f,
                            const std::int32_t* leaf_c = nullptr) noexcept;

ObliqueSplitCandidate find_sym_oblique_split(
    const Dataset& ds, const std::uint32_t* leaf_rows, std::size_t n_root, bool is_contiguous,
    const LeafId* leaf_ids, std::size_t n_leaves, const float* g_seq, const float* h_seq,
    const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
    const double* parent_score, std::size_t tree_index, int level, const Params& params,
    ObliqueScratch& scratch, SymmetricWorkspace& sym, const std::int16_t* codes_override = nullptr,
    std::size_t n_rows_override = 0U, std::size_t depth_limit = 0U, std::size_t n_small = 0U,
    const std::uint8_t* small_bit = nullptr) noexcept;

ObliqueSplitCandidate find_sym_oblique_split_sampled(
    const Dataset& ds, const std::uint32_t* rows, std::size_t n_root, bool is_contiguous,
    const LeafId* leaf_ids, std::size_t n_leaves, const float* g_seq, const float* h_seq,
    const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
    const double* parent_score, std::size_t tree_index, int level, const Params& params,
    ObliqueScratch& scratch, SymmetricWorkspace& sym);

void build_efb_bundles(const Dataset& ds, const Params& params, SymmetricWorkspace& sym,
                       std::size_t& total_bins);

void expand_efb_member(const SymmetricWorkspace& sym, std::uint32_t f, std::size_t stride,
                       std::size_t n_leaves, const double* leaf_g, const double* leaf_h,
                       const std::int32_t* leaf_c, HistBin* hist_f) noexcept;

// build_sym_feature_hist for 1..4 features at once (no chunk waves), bit-identical to calling it
// per feature with allow_wave = false.
void build_sym_feature_hist_group(std::size_t n_feat, const std::uint8_t* const* cols,
                                  const std::size_t* strides, HistBin* const* hist_fs,
                                  HistBin* const* prev_fs, const std::uint32_t* rows,
                                  std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                                  const float* g_seq, const float* h_seq, std::size_t d,
                                  std::size_t depth_limit, std::size_t n_leaves,
                                  std::size_t n_small, const std::uint8_t* small_bit,
                                  SymmetricWorkspace& sym,
                                  const std::int32_t* leaf_c = nullptr,
                                  bool regq = false, bool skip_conv = false) noexcept;

// Per-tree oblique pool: 1..4 uint8_t binned code columns using dedicated obl_pool buffers.
void build_obl_pool_hist_group(std::size_t n_feat, const std::uint8_t* const* cols,
                               const std::size_t* strides, HistBin* const* hist_fs,
                               HistBin* const* prev_fs, const std::uint32_t* rows,
                               std::size_t n_root, bool is_contiguous, const LeafId* leaf_ids,
                               const float* g_seq, const float* h_seq, std::size_t d,
                               std::size_t depth_limit, std::size_t n_leaves, std::size_t n_small,
                               const std::uint8_t* small_bit, SymmetricWorkspace& sym,
                               const std::int32_t* leaf_c, bool use_sub, bool regq,
                               bool skip_conv = false) noexcept;

// Histograms per task (4, 2 or 1) when n_tasks histograms are spread over nt threads: the largest
// group that does not raise the per-thread work, i.e. rounds(g) * g <= rounds(1), where
// rounds(g) = ceil(ceil(n_tasks / g) / nt). Grouping then only adds the gain of filling several
// histograms per sweep. Scheduling only: it never changes the results.
inline std::size_t hist_group_size(std::size_t n_tasks, std::size_t nt) noexcept {
    if (nt <= 1U) {
        return 4U;
    }
    const auto rounds = [n_tasks, nt](std::size_t g) {
        const std::size_t groups = (n_tasks + g - 1U) / g;
        return (groups + nt - 1U) / nt;
    };
    const std::size_t base = rounds(1U);
    for (const std::size_t g : {std::size_t{4}, std::size_t{2}}) {
        if (rounds(g) * g <= base) {
            return g;
        }
    }
    return 1U;
}

} // namespace miter::sym_detail
