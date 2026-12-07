// Internal to the symmetric (oblivious) tree learner: shared types and the functions the
// split searches in symmetric_{axis,ctr,efb,oblique}.cpp export to symmetric_tree.cpp.
#pragma once

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
#include <arm_neon.h>
#endif

#include "core/categorical.hpp"
#include "core/ctr.hpp"
#include "core/exp_noise.hpp"
#include "core/histogram.hpp"
#include "core/oblique.hpp"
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
struct UgNoise {
    const double* phi = nullptr;
    double d0 = std::numeric_limits<double>::infinity();
};

inline UgNoise ug_noise_of(const SymmetricWorkspace& sym) noexcept {
    UgNoise pq;
    if (sym.ug_pq_active) {
        pq.phi = sym.ug_phi.data();
        pq.d0 = sym.ug_d0;
    }
    return pq;
}

inline double ug_child_q(const UgNoise* pq, std::size_t l, double g, double h, std::int32_t c,
                         double q) noexcept {
    return (pq == nullptr)
               ? q
               : exp_noise::child_q(pq->phi[l], pq->d0, g, h, static_cast<double>(c), q);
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

// MITER_EXP_UGAIN: eval_multi_leaf_gain with the debiased child scores (G^2 - Q) / (H + lam).
// parent_score holds the parents' debiased scores (ugain_parent_scores).
inline bool eval_multi_leaf_gain_ug(const double* gl_arr, const double* hl_arr,
                                    const std::int32_t* cl_arr, const double* ql_arr,
                                    const double* leaf_g, const double* leaf_h,
                                    const std::int32_t* leaf_c, const double* leaf_q,
                                    const double* parent_score, std::size_t n_leaves, double lam,
                                    double min_h, std::int32_t min_c, double min_gain,
                                    double& total_gain_out, const UgNoise* pq = nullptr) noexcept {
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
        const double gl = gl_arr[l];
        const double gr = leaf_g[l] - gl;
        const double ql = ug_child_q(pq, l, gl, hl, cl, ql_arr[l]);
        const double qr = ug_child_q(pq, l, gr, hr, cr, leaf_q[l] - ql_arr[l]);
        total_gain += (gl * gl - ql) / (hl + lam) + (gr * gr - qr) / (hr + lam) - parent_score[l];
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
                                const UgNoise* pq = nullptr) noexcept {
    for (std::size_t l = 0; l < n_leaves; ++l) {
        // MITER_EXP_UGAIN=pq: the parent's Q is H * its posterior phi.
        const double q = (pq == nullptr) ? leaf_q[l] : leaf_h[l] * pq->phi[l];
        out[l] = (leaf_c[l] > 0 && (leaf_h[l] + lam) > 0.0)
                     ? (leaf_g[l] * leaf_g[l] - q) / (leaf_h[l] + lam)
                     : 0.0;
    }
}

// MITER_EXP_UGAIN: Q histogram of one feature column (the sum of g^2 per leaf and bin, one double
// per cell). Rows in increasing t.
inline void ugain_build_qhist(const std::uint8_t* col, const std::uint32_t* rows,
                              std::size_t n_root, bool is_contiguous, const std::uint8_t* leaf_ids,
                              const float* g2, std::size_t n_leaves, std::size_t stride,
                              double* qh) noexcept {
    std::memset(static_cast<void*>(qh), 0, n_leaves * stride * sizeof(double));
    for (std::size_t t = 0; t < n_root; ++t) {
        const std::size_t r = is_contiguous ? t : rows[t];
        qh[static_cast<std::size_t>(leaf_ids[t]) * stride + col[r]] += static_cast<double>(g2[t]);
    }
}

// MITER_EXP_UGAIN with histogram subtraction: the Q histograms of the small children only, one
// per pair p at [p * stride, (p + 1) * stride), from the small-row buffers
// (collect_small_pair_rows, row order). g^2 is formed in float from small_g, the same value ug_g2
// holds for that row. ugain_reconstruct_q then places them and sets each large child =
// parent - small.
inline void ugain_build_qhist_small(const std::uint8_t* col, const std::uint32_t* small_rows,
                                    const std::uint8_t* small_pairs, const float* small_g,
                                    std::size_t n_small, std::size_t n_pairs, std::size_t stride,
                                    double* qh) noexcept {
    std::memset(static_cast<void*>(qh), 0, n_pairs * stride * sizeof(double));
    for (std::size_t s = 0; s < n_small; ++s) {
        const float gv = small_g[s];
        const float g2 = gv * gv;
        qh[static_cast<std::size_t>(small_pairs[s]) * stride + col[small_rows[s]]] +=
            static_cast<double>(g2);
    }
}

// The Q twin of reconstruct_sym_hist_from_small: the level's Q histogram of n_pairs * 2 leaves
// into dst from the small children's (small, pair p at p * stride) and the previous level's
// (prev): small child = small, large child = prev - small, the same values. dst may be small
// (as reconstruct_sym_hist_from_small) or prev (in place, so the level needs no copy into the
// next level's prev): pairs go right to left and each pair reads its slot before writing slots
// 2p and 2p + 1 >= p, so no unread input is overwritten. Leaves without rows are left as they are.
inline void ugain_reconstruct_q(double* dst, const double* small, const double* prev,
                                const std::uint8_t* small_bit, std::size_t n_pairs,
                                std::size_t stride, const std::int32_t* leaf_c) noexcept {
    for (std::size_t p = n_pairs; p > 0U; --p) {
        const std::size_t pp = p - 1U;
        const std::size_t sb = small_bit[pp];
        const std::size_t small_l = 2U * pp + sb;
        const std::size_t large_l = 2U * pp + (1U - sb);
        if (leaf_c != nullptr && leaf_c[small_l] == 0) {
            if (leaf_c[large_l] > 0 && dst + large_l * stride != prev + pp * stride) {
                std::memmove(static_cast<void*>(dst + large_l * stride),
                             static_cast<const void*>(prev + pp * stride), stride * sizeof(double));
            }
            continue;
        }
        const double* src_small = small + pp * stride;
        const double* src_prev = prev + pp * stride;
        double* dst_small = dst + small_l * stride;
        double* dst_large = dst + large_l * stride;
        for (std::size_t b = 0U; b < stride; ++b) {
            const double sv = src_small[b];
            const double pv = src_prev[b];
            dst_small[b] = sv;
            dst_large[b] = pv - sv;
        }
    }
}

// ugain_build_qhist_small summing each small child straight into its slot of qprev (kept levels of
// the slot layout): slot_ids[s] is row s's slot; the small children's slots are zeroed first.
inline void ugain_build_qhist_slots(const std::uint8_t* col, const std::uint32_t* small_rows,
                                    const std::uint8_t* slot_ids, const float* small_g,
                                    std::size_t n_small, std::size_t stride, double* qprev,
                                    const std::uint16_t* slot, const std::uint8_t* small_bit,
                                    std::size_t n_pairs, const std::int32_t* leaf_c) noexcept {
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::size_t s_l = 2U * p + small_bit[p];
        if (leaf_c[s_l] > 0) {
            std::memset(static_cast<void*>(qprev + static_cast<std::size_t>(slot[s_l]) * stride), 0,
                        stride * sizeof(double));
        }
    }
    for (std::size_t s = 0; s < n_small; ++s) {
        const float gv = small_g[s];
        const float g2 = gv * gv;
        qprev[static_cast<std::size_t>(slot_ids[s]) * stride + col[small_rows[s]]] +=
            static_cast<double>(g2);
    }
}

// MITER_EXP_UGAIN Q histograms in the slot layout of build_sym_feature_hist_group's G/H
// (AxisSlotPlan, d >= 1): the small children are in qh by pair, or (kept level) already in their
// own slots of qprev; each large child = parent - small in place in the parent's slot of qprev
// (the parent itself when the small child is empty). The same values as ugain_reconstruct_q.
inline void ugain_q_slots(const double* qh, double* qprev, const std::uint16_t* slot, bool keep,
                          const std::uint8_t* small_bit, std::size_t n_pairs, std::size_t stride,
                          const std::int32_t* leaf_c) noexcept {
    for (std::size_t p = 0; p < n_pairs; ++p) {
        const std::size_t s_l = 2U * p + small_bit[p];
        const std::size_t l_l = 2U * p + (1U - small_bit[p]);
        if (leaf_c[s_l] <= 0) {
            continue;
        }
        // Kept level: the small child was summed in its own slot (ugain_build_qhist_slots).
        const double* src =
            keep ? qprev + static_cast<std::size_t>(slot[s_l]) * stride : qh + p * stride;
        double* dl = qprev + static_cast<std::size_t>(slot[l_l]) * stride;
        for (std::size_t b = 0U; b < stride; ++b) {
            dl[b] = dl[b] - src[b];
        }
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
inline void sym_accum_leaf_ugain(const HistBin* __restrict hp, const double* __restrict qp,
                                 std::size_t T, bool check_nan, std::size_t nan_bin, double lg,
                                 double lh, std::int32_t lc, double lq, double ps, double lam,
                                 double min_h, std::int32_t min_c, double* __restrict totB,
                                 std::uint8_t* __restrict badB, std::uint8_t* __restrict anyB,
                                 double* __restrict totA, std::uint8_t* __restrict badA,
                                 std::uint8_t* __restrict anyA, const UgNoise* pq = nullptr,
                                 std::size_t leaf = 0U) noexcept {
    if (lc <= 1) {
        return;
    }
    const double hz = 1e-12 * lh;
    const HistBin nb = check_nan ? hp[nan_bin] : HistBin{};
    const double nq = check_nan ? qp[nan_bin] : 0.0;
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
        const double gr = lg - gv;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
        if (pq != nullptr) {
            // Both children at once (lane 0 left, lane 1 right): exp_noise::child_q's operations,
            // each correctly rounded per lane, its branches as lane selects.
            const double phi = pq->phi[leaf];
            const double d0 = pq->d0;
            const float64x2_t vg = {gv, gr};
            const float64x2_t vh = {hv, hr};
            const float64x2_t vq = {qv, lq - qv};
            const float64x2_t vphi = vdupq_n_f64(phi);
            const float64x2_t vgg = vmulq_f64(vg, vg);
            const float64x2_t v_hphi = vmulq_f64(vh, vphi);
            float64x2_t vcq = v_hphi;
            const bool c2l = static_cast<double>(cv) >= 2.0;
            const bool c2r = static_cast<double>(cr) >= 2.0;
            if (!std::isinf(d0) && (c2l || c2r)) {
                const float64x2_t vc = {static_cast<double>(cv), static_cast<double>(cr)};
                const float64x2_t vd0 = vdupq_n_f64(d0);
                const float64x2_t va = vsubq_f64(vq, vdivq_f64(vgg, vc));
                // std::max(a, 0.0) = (a < 0.0) ? 0.0 : a.
                const float64x2_t vs =
                    vbslq_f64(vcltq_f64(va, vdupq_n_f64(0.0)), vdupq_n_f64(0.0), va);
                const float64x2_t vnum =
                    vaddq_f64(vmulq_f64(vd0, vphi), vdivq_f64(vmulq_f64(vs, vc), vh));
                const float64x2_t vfull =
                    vdivq_f64(vmulq_f64(vh, vnum), vsubq_f64(vaddq_f64(vd0, vc), vdupq_n_f64(1.0)));
                const uint64x2_t use_full = {c2l ? ~std::uint64_t{0} : 0U,
                                             c2r ? ~std::uint64_t{0} : 0U};
                vcq = vbslq_f64(use_full, vfull, v_hphi);
            }
            // !(H > 0): 0.
            vcq = vbslq_f64(vcgtq_f64(vh, vdupq_n_f64(0.0)), vcq, vdupq_n_f64(0.0));
            const float64x2_t vt = vdivq_f64(vsubq_f64(vgg, vcq), vaddq_f64(vh, vdupq_n_f64(lam)));
            term_out = (vgetq_lane_f64(vt, 0) + vgetq_lane_f64(vt, 1)) - ps;
            return 1U;
        }
#endif
        const double qv2 = ug_child_q(pq, leaf, gv, hv, cv, qv);
        const double qr = ug_child_q(pq, leaf, gr, hr, cr, lq - qv);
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
    double g = 0.0;
    double h = 0.0;
    double q = 0.0;
    std::int32_t c = 0;
    double term = 0.0;
    // eval_state is a pure function of (g, h, c, q): where a bin adds nothing (an empty cell,
    // most of them in deep levels) the running sums keep their bits and the previous bin's
    // states and terms are reused, the same values as evaluating again. A cell with c = 0 and
    // g, h, q all +-0 adds nothing: the running sums start at +0 and a round-to-nearest sum is
    // -0 only when both terms are -0, so they are never -0 and x + (+-0) = x.
    const auto nonzero = [](const HistBin& cell, double qv) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cell.c)) |
                (std::bit_cast<std::uint64_t>(cell.g) << 1U) |
                (std::bit_cast<std::uint64_t>(cell.h) << 1U) |
                (std::bit_cast<std::uint64_t>(qv) << 1U)) != 0U;
    };
    std::uint64_t pg = 0U;
    std::uint64_t ph = 0U;
    std::uint64_t pqb = 0U;
    std::int32_t pc = 0;
    double termB = 0.0;
    double termA = 0.0;
    std::uint8_t stB = eval_state(g, h, c, q, termB);
    std::uint8_t stA = check_nan ? eval_state(g + nb.g, h + nb.h, c + nb.c, q + nq, termA) : 0U;
    // Each bin: add its cell to the running sums (no rows left on the right: the scan ends, every
    // later position has an empty right side), re-evaluate if they changed, record the states.
    if (static_cast<std::size_t>(lc) * 12U < T) {
        // Few rows: most cells are empty. Find the next non-empty cell, then give the run of
        // empty bins before it the current states in tight loops (the same per-bin adds).
        const auto fill = [](std::uint8_t st, double tv, double* __restrict tot,
                             std::uint8_t* __restrict bad, std::uint8_t* __restrict any,
                             std::size_t b0, std::size_t b1) noexcept {
            if (st == 1U) {
                for (std::size_t i = b0; i < b1; ++i) {
                    tot[i] += tv;
                }
                std::memset(any + b0, 1, b1 - b0);
            } else if (st == 2U) {
                std::memset(bad + b0, 1, b1 - b0);
            }
        };
        std::size_t b0 = 0U;
        while (b0 < T) {
            std::size_t b = b0;
            while (b < T && !nonzero(hp[b], qp[b])) {
                ++b;
            }
            fill(stB, termB, totB, badB, anyB, b0, b);
            if (check_nan) {
                fill(stA, termA, totA, badA, anyA, b0, b);
            }
            if (b == T) {
                break;
            }
            g += hp[b].g;
            h += hp[b].h;
            c += hp[b].c;
            q += qp[b];
            if (lc - c <= 0) {
                return;
            }
            const auto ug = std::bit_cast<std::uint64_t>(g);
            const auto uh = std::bit_cast<std::uint64_t>(h);
            const auto uq = std::bit_cast<std::uint64_t>(q);
            if (c != pc || ug != pg || uh != ph || uq != pqb) {
                pc = c;
                pg = ug;
                ph = uh;
                pqb = uq;
                stB = eval_state(g, h, c, q, termB);
                if (check_nan) {
                    stA = eval_state(g + nb.g, h + nb.h, c + nb.c, q + nq, termA);
                }
            }
            put(stB, termB, totB, badB, anyB, b);
            if (check_nan) {
                put(stA, termA, totA, badA, anyA, b);
            }
            b0 = b + 1U;
        }
    } else {
        for (std::size_t b = 0U; b < T; ++b) {
            g += hp[b].g;
            h += hp[b].h;
            c += hp[b].c;
            q += qp[b];
            if (lc - c <= 0) {
                return;
            }
            const auto ug = std::bit_cast<std::uint64_t>(g);
            const auto uh = std::bit_cast<std::uint64_t>(h);
            const auto uq = std::bit_cast<std::uint64_t>(q);
            if (c != pc || ug != pg || uh != ph || uq != pqb) {
                pc = c;
                pg = ug;
                ph = uh;
                pqb = uq;
                stB = eval_state(g, h, c, q, termB);
                if (check_nan) {
                    stA = eval_state(g + nb.g, h + nb.h, c + nb.c, q + nq, termA);
                }
            }
            put(stB, termB, totB, badB, anyB, b);
            if (check_nan) {
                put(stA, termA, totA, badA, anyA, b);
            }
        }
    }
    if (check_nan) {
        g += hp[T].g;
        h += hp[T].h;
        c += hp[T].c;
        q += qp[T];
        if (lc - c <= 0) {
            return;
        }
        put(eval_state(g, h, c, q, term), term, totB, badB, anyB, T);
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

    // lfh[l] / lqh[l]: leaf l's histogram and Q histogram (lqh null: no UGAIN).
    void run(const HistBin* const* lfh, std::size_t n_leaves, std::size_t T, std::size_t nan_bin,
             bool check_nan, const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
             const double* parent_score, double lam, double min_h, std::int32_t min_c,
             const double* const* lqh = nullptr, const double* leaf_q = nullptr,
             const UgNoise* pq = nullptr) noexcept {
        const std::size_t nB = check_nan ? (T + 1U) : T;
        std::memset(static_cast<void*>(totB), 0, nB * sizeof(double));
        std::memset(static_cast<void*>(badB), 0, nB);
        std::memset(static_cast<void*>(anyB), 0, nB);
        if (check_nan) {
            std::memset(static_cast<void*>(totA), 0, T * sizeof(double));
            std::memset(static_cast<void*>(badA), 0, T);
            std::memset(static_cast<void*>(anyA), 0, T);
        }
        if (lqh != nullptr) {
            // MITER_EXP_UGAIN: parent_score holds the debiased parent scores.
            for (std::size_t l = 0; l < n_leaves; ++l) {
                sym_accum_leaf_ugain(lfh[l], lqh[l], T, check_nan, nan_bin, leaf_g[l], leaf_h[l],
                                     leaf_c[l], leaf_q[l], parent_score[l], lam, min_h, min_c, totB,
                                     badB, anyB, totA, badA, anyA, pq, l);
            }
            return;
        }
        for (std::size_t l = 0; l < n_leaves; ++l) {
            const HistBin* hp = lfh[l];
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
                   const std::vector<CtrProjection>& used_projs, const std::uint8_t* leaf_ids,
                   const std::uint32_t* rows, std::size_t n_root, bool is_contiguous,
                   std::size_t n_leaves, const float* g_seq, const float* h_seq,
                   const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
                   const double* parent_score, double lam, double min_h, std::int32_t min_c,
                   double min_gain, const Params& params, std::size_t tree_index, std::size_t depth,
                   std::size_t depth_limit, std::size_t n_small, const std::uint8_t* small_bit,
                   int n_threads, SymmetricWorkspace& sym, const CtrGrowContext& ctr_ctx);

// The hessian left of position b_last (the default direction of missing values): the sum, bin
// b = 0..b_last outer and leaf l inner (leaves with rows), of every nonzero lfh[l][b].h,
// in exactly that order. With many leaves the cells are read leaf by leaf (contiguous, not
// strided across leaves), the nonzero values placed by bin (a counting sort, stable in l) and
// then summed: the same additions in the same order.
inline double sym_cum_left_h(const HistBin* const* lfh, std::size_t n_leaves,
                             const std::int32_t* leaf_c, std::size_t b_last) noexcept {
    double cum = 0.0;
    if (n_leaves <= 4U) {
        for (std::size_t b = 0; b <= b_last; ++b) {
            for (std::size_t l = 0; l < n_leaves; ++l) {
                if (leaf_c[l] > 0) {
                    const double hv = lfh[l][b].h;
                    if (hv != 0.0) {
                        cum += hv;
                    }
                }
            }
        }
        return cum;
    }
    // Blocks of kB bins: each leaf's kB cells copied (contiguous reads) into a leaf-major tile,
    // then summed bin by bin, leaf by leaf: the same additions in the same order.
    constexpr std::size_t kB = 8U;
    double tile[kSymMaxLeaves * kB];
    for (std::size_t b0 = 0; b0 <= b_last; b0 += kB) {
        const std::size_t nb = (b_last + 1U - b0 < kB) ? (b_last + 1U - b0) : kB;
        std::size_t n_act = 0U;
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (leaf_c[l] > 0) {
                const HistBin* row = lfh[l] + b0;
                double* dst = tile + n_act * kB;
                for (std::size_t j = 0; j < nb; ++j) {
                    dst[j] = row[j].h;
                }
                ++n_act;
            }
        }
        for (std::size_t j = 0; j < nb; ++j) {
            for (std::size_t i = 0; i < n_act; ++i) {
                const double hv = tile[i * kB + j];
                if (hv != 0.0) {
                    cum += hv;
                }
            }
        }
    }
    return cum;
}

// The missing-value direction of a split after bin b_last: cum >= total_h - cum, with cum the
// sum sym_cum_left_h forms. Decided from a leaf-by-leaf sum E of the same terms (one contiguous
// pass) when E's rounding cannot change the answer, else from sym_cum_left_h itself. Two sums of
// the same n terms in any orders differ by at most 2 * gamma_n * sum|h| (gamma_n = n u / (1 - n u),
// u = 2^-53); the margin below is several times that plus the rounding of the comparison itself,
// so a decision taken from E is the one the exact-order sum gives.
inline bool sym_nan_go_left(const HistBin* const* lfh, std::size_t n_leaves,
                            const std::int32_t* leaf_c, std::size_t b_last,
                            double total_h) noexcept {
    double est = 0.0;
    double abs_sum = 0.0;
    std::size_t n_terms = 0U;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        if (leaf_c[l] > 0) {
            const HistBin* row = lfh[l];
            for (std::size_t b = 0; b <= b_last; ++b) {
                const double hv = row[b].h;
                est += hv;
                abs_sum += std::abs(hv);
                n_terms += (hv != 0.0) ? 1U : 0U;
            }
        }
    }
    constexpr double kU = 0x1p-53;
    const double nu = static_cast<double>(n_terms + 1U) * kU;
    const double err = 4.0 * nu * abs_sum + 1e-290;
    const double margin = est - (total_h - est);
    const double slack = 2.0 * err + 8.0 * kU * (std::abs(est) + std::abs(total_h) + err) + 1e-290;
    if (nu < 1e-3 && margin > slack) {
        return true;
    }
    if (nu < 1e-3 && margin < -slack) {
        return false;
    }
    const double cum = sym_cum_left_h(lfh, n_leaves, leaf_c, b_last);
    return cum >= (total_h - cum);
}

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

/// reconstruct_sym_hist_from_small into dst (= small, or = prev_f in place) from the small
/// children's histograms in small (pair p at p * stride) and the previous level's (prev_f).
void reconstruct_sym_hist_into(HistBin* dst, const HistBin* small, const HistBin* prev_f,
                               const std::uint8_t* small_bit, std::size_t n_pairs,
                               std::size_t stride, const std::int32_t* leaf_c) noexcept;

/// Level histogram of n_pairs * 2 leaves from the small children's (first n_pairs * stride entries
/// of hist_f) and the previous level's (prev_f): large = parent - small, written in place.
void reconstruct_sym_hist_from_small(HistBin* hist_f, const HistBin* prev_f,
                                     const std::uint8_t* small_bit, std::size_t n_pairs,
                                     std::size_t stride,
                                     const std::int32_t* leaf_c = nullptr) noexcept;

// lfh[l] / lqh[l]: leaf l's histogram and (MITER_EXP_UGAIN, else null) Q histogram.
AxisSplitCandidate
scan_sym_axis_feature(const Dataset& ds, std::uint32_t f, std::uint16_t nb, bool has_nan,
                      std::size_t n_leaves, const HistBin* const* lfh, const double* leaf_g,
                      const double* leaf_h, const std::int32_t* leaf_c, const double* parent_score,
                      double total_h, double lam, double min_h, std::int32_t min_c, double min_gain,
                      const Params& params, std::size_t tree_index, int level,
                      double gain_floor = -std::numeric_limits<double>::infinity(),
                      const double* const* lqh = nullptr, const double* leaf_q = nullptr,
                      const UgNoise* pq = nullptr) noexcept;

CatSplitCandidate scan_sym_cat_feature(std::uint32_t f, std::uint16_t nb, std::size_t n_leaves,
                                       const HistBin* fh, const double* leaf_g,
                                       const double* leaf_h, const std::int32_t* leaf_c,
                                       double total_h, double lam, double min_h, std::int32_t min_c,
                                       double min_gain, const Params& params,
                                       const double* qh = nullptr, const double* leaf_q = nullptr,
                                       double ebcat_v = -1.0, const UgNoise* pq = nullptr,
                                       bool eb_own_prior = false) noexcept;

std::size_t collect_small_pair_rows(const std::uint8_t* leaf_ids, const std::uint32_t* rows,
                                    std::size_t n_root, bool is_contiguous, const float* g_seq,
                                    const float* h_seq, const std::int32_t* leaf_c,
                                    std::size_t n_leaves, int n_threads, SymmetricWorkspace& sym,
                                    std::uint8_t* small_bit_out) noexcept;

void build_sym_feature_hist(const std::uint8_t* col, const std::uint32_t* rows, std::size_t n_root,
                            bool is_contiguous, const std::uint8_t* leaf_ids, const float* g_seq,
                            const float* h_seq, std::size_t d, std::size_t depth_limit,
                            std::size_t n_leaves, std::size_t stride, bool allow_wave,
                            int n_threads, std::size_t n_small, const std::uint8_t* small_bit,
                            SymmetricWorkspace& sym, HistBin* hist_f, HistBin* prev_f,
                            const std::int32_t* leaf_c = nullptr) noexcept;

ObliqueSplitCandidate find_sym_oblique_split(
    const Dataset& ds, const std::uint32_t* leaf_rows, std::size_t n_root, bool is_contiguous,
    const std::uint8_t* leaf_ids, std::size_t n_leaves, const float* g_seq, const float* h_seq,
    const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
    const double* parent_score, std::size_t tree_index, int level, const Params& params,
    ObliqueScratch& scratch, SymmetricWorkspace& sym, const std::int16_t* codes_override = nullptr,
    std::size_t n_rows_override = 0U) noexcept;

ObliqueSplitCandidate find_sym_oblique_split_sampled(
    const Dataset& ds, const std::uint32_t* rows, std::size_t n_root, bool is_contiguous,
    const std::uint8_t* leaf_ids, std::size_t n_leaves, const float* g_seq, const float* h_seq,
    const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
    const double* parent_score, std::size_t tree_index, int level, const Params& params,
    ObliqueScratch& scratch, SymmetricWorkspace& sym);

void build_efb_bundles(const Dataset& ds, const Params& params, SymmetricWorkspace& sym,
                       std::size_t& total_bins);

void expand_efb_member(const SymmetricWorkspace& sym, std::uint32_t f, std::size_t stride,
                       std::size_t n_leaves, const double* leaf_g, const double* leaf_h,
                       const std::int32_t* leaf_c, HistBin* hist_f) noexcept;

// Slot-mapped axis histograms (histogram subtraction, the grouped numeric features): a level kept
// for the next one lives in the feature's prev_fs region, leaf l at slot[l] * stride. A large
// child takes its parent's slot (subtracted in place, or the parent itself when the small child
// is empty, never copied); a small child takes the lowest slot no parent with rows holds. The
// last level (not kept) leaves its small children in hist_fs at pair l / 2. where[l]: 0 = no rows,
// 1 = prev_fs slot, 2 = hist_fs at pair l / 2.
struct AxisSlotPlan {
    bool on = false;   // the slot layout is in use (else leaf l at l * stride of hist_fs)
    bool keep = false; // the next level needs this one as its parent
    std::array<std::uint16_t, kSymMaxLeaves> slot{};
    std::array<std::uint8_t, kSymMaxLeaves> where{};
};

// The plan of level d; prev_slot holds the previous level's slots and is updated when kept.
inline void plan_axis_slots(AxisSlotPlan& plan, bool on, std::size_t d, std::size_t depth_limit,
                            std::size_t n_leaves, const std::int32_t* leaf_c,
                            const std::uint8_t* small_bit,
                            std::array<std::uint16_t, kSymMaxLeaves>& prev_slot) noexcept {
    plan.on = on;
    plan.keep = on && (d + 1U < depth_limit);
    if (!on) {
        return;
    }
    if (d == 0U) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            plan.slot[l] = static_cast<std::uint16_t>(l);
            plan.where[l] = (leaf_c[l] > 0) ? 1U : 0U;
        }
    } else {
        const std::size_t n_pairs = n_leaves / 2U;
        std::array<std::uint8_t, kSymMaxLeaves> used{};
        for (std::size_t p = 0; p < n_pairs; ++p) {
            if (leaf_c[2U * p] + leaf_c[2U * p + 1U] > 0) {
                used[prev_slot[p]] = 1U;
            }
        }
        std::size_t next_free = 0U;
        for (std::size_t p = 0; p < n_pairs; ++p) {
            const std::size_t s_l = 2U * p + small_bit[p];
            const std::size_t l_l = 2U * p + (1U - small_bit[p]);
            plan.slot[s_l] = 0U;
            plan.slot[l_l] = 0U;
            plan.where[s_l] = 0U;
            plan.where[l_l] = 0U;
            if (leaf_c[l_l] > 0) {
                plan.slot[l_l] = prev_slot[p];
                plan.where[l_l] = 1U;
            }
            if (leaf_c[s_l] > 0) {
                if (plan.keep) {
                    while (used[next_free] != 0U) {
                        ++next_free;
                    }
                    used[next_free] = 1U;
                    plan.slot[s_l] = static_cast<std::uint16_t>(next_free);
                    plan.where[s_l] = 1U;
                } else {
                    plan.where[s_l] = 2U;
                }
            }
        }
    }
    if (plan.keep) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            prev_slot[l] = plan.slot[l];
        }
    }
}

// build_sym_feature_hist for 1..4 features at once (no chunk waves), the same sums as calling it
// per feature with allow_wave = false. Leaf l's histogram of feature gi is at
// leaf_fh[gi * kSymMaxLeaves + l]: in hist_fs at l * stride without a slot plan (plan.on false),
// else where the plan puts it.
void build_sym_feature_hist_group(
    std::size_t n_feat, const std::uint8_t* const* cols, const std::size_t* strides,
    HistBin* const* hist_fs, HistBin* const* prev_fs, const std::uint32_t* rows, std::size_t n_root,
    bool is_contiguous, const std::uint8_t* leaf_ids, const float* g_seq, const float* h_seq,
    std::size_t d, std::size_t depth_limit, std::size_t n_leaves, std::size_t n_small,
    const std::uint8_t* small_bit, SymmetricWorkspace& sym, const std::int32_t* leaf_c,
    const AxisSlotPlan& plan, const HistBin** leaf_fh) noexcept;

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
