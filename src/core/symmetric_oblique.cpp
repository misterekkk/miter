// Symmetric trees: oblique (projection) split search, full and row-sampled.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && !defined(MITER_NO_AVX2)
#include <immintrin.h>
#endif

#include "core/categorical.hpp"
#include "core/exp_fast.hpp"
#include "core/rng.hpp"
#include "core/simd_math.hpp"
#include "core/symmetric_internal.hpp"
#include "core/tree_learner.hpp"
#include "data/quantizer.hpp"
#include "model/evaluator.hpp"
#include "model/oblique_route.hpp"
#include "util/fast_div.hpp"
#include "util/threading.hpp"

namespace miter::sym_detail {

namespace {

void gather_sym_block_features(const std::int16_t* codes, std::size_t n_rows,
                               const std::uint32_t* leaf_rows, bool is_contiguous, std::size_t mb0,
                               std::size_t len, std::size_t n_used, const std::uint32_t* used_feats,
                               std::int16_t* feat_tile, const std::int16_t** col_ptrs) noexcept {
    if (is_contiguous) {
        for (std::size_t u = 0; u < n_used; ++u) {
            col_ptrs[u] = codes + static_cast<std::size_t>(used_feats[u]) * n_rows + mb0;
        }
        return;
    }
    const std::uint32_t* lr = leaf_rows + mb0;
    for (std::size_t u = 0; u < n_used; ++u) {
        const std::int16_t* src = codes + static_cast<std::size_t>(used_feats[u]) * n_rows;
        std::int16_t* dst = feat_tile + u * kObliqueMicroBlock;
        col_ptrs[u] = dst;
        for (std::size_t i = 0; i < len; ++i) {
            dst[i] = src[lr[i]];
        }
    }
}

void sym_oblique_pass1_chunk(const std::int16_t* codes, std::size_t n_rows,
                             const std::uint32_t* leaf_rows, std::size_t n_root, bool is_contiguous,
                             std::size_t r0, std::size_t r1, std::size_t m,
                             const ObliqueCandMeta* metas, std::size_t n_used,
                             const std::uint32_t* used_feats, bool any_has_nan, bool store_proj,
                             std::int32_t* proj_buf, std::int16_t* feat_tile,
                             const std::int16_t** col_ptrs, std::int32_t* out_pmin,
                             std::int32_t* out_pmax, std::int32_t* out_valid) noexcept {
    for (std::size_t j = 0; j < m; ++j) {
        out_pmin[j] = std::numeric_limits<std::int32_t>::max();
        out_pmax[j] = std::numeric_limits<std::int32_t>::min();
        out_valid[j] = 0;
    }

    for (std::size_t mb0 = r0; mb0 < r1; mb0 += kObliqueMicroBlock) {
        const std::size_t len = std::min(kObliqueMicroBlock, r1 - mb0);
        gather_sym_block_features(codes, n_rows, leaf_rows, is_contiguous, mb0, len, n_used,
                                  used_feats, feat_tile, col_ptrs);
        for (std::size_t j = 0; j < m; ++j) {
            const ObliqueCandMeta& cm = metas[j];
            if (cm.k < 2U) {
                continue;
            }
            const std::int16_t* c0 = col_ptrs[cm.uf[0]];
            const std::int16_t* c1 = col_ptrs[cm.uf[1]];
            const std::int32_t w0 = cm.w[0];
            const std::int32_t w1 = cm.w[1];
            std::int32_t lmin = out_pmin[j];
            std::int32_t lmax = out_pmax[j];
            std::int32_t* p_dst = store_proj ? (proj_buf + j * n_root + mb0) : nullptr;

            if (!any_has_nan || cm.has_nan == 0U) {
                if (cm.k == 2U) {
                    if (store_proj) {
                        for (std::size_t i = 0; i < len; ++i) {
                            const std::int32_t p32 = w0 * c0[i] + w1 * c1[i];
                            p_dst[i] = p32;
                            lmin = (p32 < lmin) ? p32 : lmin;
                            lmax = (p32 > lmax) ? p32 : lmax;
                        }
                    } else {
                        for (std::size_t i = 0; i < len; ++i) {
                            const std::int32_t p32 = w0 * c0[i] + w1 * c1[i];
                            lmin = (p32 < lmin) ? p32 : lmin;
                            lmax = (p32 > lmax) ? p32 : lmax;
                        }
                    }
                } else {
                    const std::int16_t* c2 = col_ptrs[cm.uf[2]];
                    const std::int32_t w2 = cm.w[2];
                    if (store_proj) {
                        for (std::size_t i = 0; i < len; ++i) {
                            const std::int32_t p32 = w0 * c0[i] + w1 * c1[i] + w2 * c2[i];
                            p_dst[i] = p32;
                            lmin = (p32 < lmin) ? p32 : lmin;
                            lmax = (p32 > lmax) ? p32 : lmax;
                        }
                    } else {
                        for (std::size_t i = 0; i < len; ++i) {
                            const std::int32_t p32 = w0 * c0[i] + w1 * c1[i] + w2 * c2[i];
                            lmin = (p32 < lmin) ? p32 : lmin;
                            lmax = (p32 > lmax) ? p32 : lmax;
                        }
                    }
                }
                out_pmin[j] = lmin;
                out_pmax[j] = lmax;
                out_valid[j] += static_cast<std::int32_t>(len);
            } else {
                const std::int16_t* c2 = col_ptrs[cm.uf[2]];
                const std::int32_t w2 = cm.w[2];
                constexpr std::int32_t kLo = std::numeric_limits<std::int32_t>::max();
                constexpr std::int32_t kHi = std::numeric_limits<std::int32_t>::min();
                std::int32_t vc = out_valid[j];
                if (store_proj) {
                    for (std::size_t i = 0; i < len; ++i) {
                        const std::int16_t x0 = c0[i];
                        const std::int16_t x1 = c1[i];
                        const std::int16_t x2 = c2[i];
                        const bool miss = (x0 == kQ16SignedNanCode) | (x1 == kQ16SignedNanCode) |
                                          (x2 == kQ16SignedNanCode);
                        const std::int32_t p32 = w0 * x0 + w1 * x1 + w2 * x2;
                        p_dst[i] = miss ? kMissingProjSentinel : p32;
                        lmin = std::min(lmin, miss ? kLo : p32);
                        lmax = std::max(lmax, miss ? kHi : p32);
                        vc += static_cast<std::int32_t>(!miss);
                    }
                } else {
                    for (std::size_t i = 0; i < len; ++i) {
                        const std::int16_t x0 = c0[i];
                        const std::int16_t x1 = c1[i];
                        const std::int16_t x2 = c2[i];
                        const bool miss = (x0 == kQ16SignedNanCode) | (x1 == kQ16SignedNanCode) |
                                          (x2 == kQ16SignedNanCode);
                        const std::int32_t p32 = w0 * x0 + w1 * x1 + w2 * x2;
                        lmin = std::min(lmin, miss ? kLo : p32);
                        lmax = std::max(lmax, miss ? kHi : p32);
                        vc += static_cast<std::int32_t>(!miss);
                    }
                }
                out_pmin[j] = lmin;
                out_pmax[j] = lmax;
                out_valid[j] = vc;
            }
        }
    }
}

#if defined(__aarch64__) && !defined(MITER_NO_NEON)
inline void store_4bytes_u32(std::uint8_t* dst, uint32x4_t vb) noexcept {
    const uint16x4_t v16 = vmovn_u32(vb);
    const uint8x8_t v8 = vmovn_u16(vcombine_u16(v16, v16));
    const std::uint32_t packed = vget_lane_u32(vreinterpret_u32_u8(v8), 0);
    std::memcpy(dst, &packed, 4U);
}
#endif

// Bins of one candidate's projections for rows [mb0, mb0 + len): from the stored projections
// when store_proj, else computed from the codes (kMissingBinSentinel where a code is missing).
void sym_oblique_pass2_bins(const std::int16_t* codes, std::size_t n_rows,
                            const std::uint32_t* leaf_rows, bool is_contiguous, std::size_t mb0,
                            std::size_t len, const ObliqueCandMeta& cm, std::int32_t pmin,
                            const ObliqueFastBin& bdiv, bool store_proj, const std::int32_t* p_col,
                            std::uint8_t* bins) noexcept {
    assert(cm.k <= 3U);
    if (bdiv.range32 != 0U) {
        assert(bdiv.slow->divisor > static_cast<std::uint64_t>(kObliqueBins) &&
               bdiv.slow->divisor < (std::uint64_t{1} << 31));
    }
    const auto pmin_u32 = static_cast<std::uint32_t>(pmin);
    if (store_proj) {
        const std::int32_t* pm = p_col + mb0;
        std::size_t i = 0U;
        if (cm.has_nan == 0U) {
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
            if (bdiv.range32 != 0U) {
                const uint32x4_t vpmin = vdupq_n_u32(pmin_u32);
                const uint32x2_t vM_lo = vdup_n_u32(bdiv.mul32);
                const uint32x4_t vM = vdupq_n_u32(bdiv.mul32);
                const uint32x2_t vR_lo = vdup_n_u32(bdiv.range32);
                const uint32x4_t vR = vdupq_n_u32(bdiv.range32);
                const uint32x4_t v1 = vdupq_n_u32(1U);
                for (; i + 8U <= len; i += 8U) {
                    const uint32x4_t d0 =
                        vsubq_u32(vreinterpretq_u32_s32(vld1q_s32(pm + i)), vpmin);
                    const uint32x4_t d1 =
                        vsubq_u32(vreinterpretq_u32_s32(vld1q_s32(pm + i + 4U)), vpmin);
                    const uint32x4_t b0 = neon_bin4_u32(d0, vM_lo, vM, vR_lo, vR, v1);
                    const uint32x4_t b1 = neon_bin4_u32(d1, vM_lo, vM, vR_lo, vR, v1);
                    const uint8x8_t v8 = vmovn_u16(vcombine_u16(vmovn_u32(b0), vmovn_u32(b1)));
                    vst1_u8(bins + i, v8);
                }
                for (; i + 4U <= len; i += 4U) {
                    const uint32x4_t d = vsubq_u32(vreinterpretq_u32_s32(vld1q_s32(pm + i)), vpmin);
                    store_4bytes_u32(bins + i, neon_bin4_u32(d, vM_lo, vM, vR_lo, vR, v1));
                }
            }
#elif defined(__AVX2__) && !defined(MITER_NO_AVX2)
            if (bdiv.range32 != 0U) {
                const __m256i vpmin = _mm256_set1_epi32(static_cast<int>(pmin_u32));
                const __m256i vM = _mm256_set1_epi32(static_cast<int>(bdiv.mul32));
                const __m256i vR = _mm256_set1_epi32(static_cast<int>(bdiv.range32));
                alignas(32) std::uint32_t tmp8[8];
                for (; i + 8U <= len; i += 8U) {
                    const __m256i vp = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pm + i));
                    const __m256i d = _mm256_sub_epi32(vp, vpmin);
                    const __m256i b = simd_math::avx2_bin8_u32(d, vM, vR);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp8), b);
                    for (std::size_t q = 0U; q < 8U; ++q) {
                        bins[i + q] = static_cast<std::uint8_t>(tmp8[q]);
                    }
                }
            }
#endif
            for (; i < len; ++i) {
                const std::uint32_t d = static_cast<std::uint32_t>(pm[i]) - pmin_u32;
                bins[i] = bdiv.bin_diff(d);
            }
        } else {
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
            if (bdiv.range32 != 0U) {
                const int32x4_t vmiss_sent = vdupq_n_s32(kMissingProjSentinel);
                const uint32x4_t vpmin = vdupq_n_u32(pmin_u32);
                const uint32x2_t vM_lo = vdup_n_u32(bdiv.mul32);
                const uint32x4_t vM = vdupq_n_u32(bdiv.mul32);
                const uint32x2_t vR_lo = vdup_n_u32(bdiv.range32);
                const uint32x4_t vR = vdupq_n_u32(bdiv.range32);
                const uint32x4_t v1 = vdupq_n_u32(1U);
                const uint32x4_t vnan_bin = vdupq_n_u32(kMissingBinSentinel);
                for (; i + 8U <= len; i += 8U) {
                    const int32x4_t vp0 = vld1q_s32(pm + i);
                    const int32x4_t vp1 = vld1q_s32(pm + i + 4U);
                    const uint32x4_t m0 = vceqq_s32(vp0, vmiss_sent);
                    const uint32x4_t m1 = vceqq_s32(vp1, vmiss_sent);
                    const uint32x4_t d0 =
                        vbicq_u32(vsubq_u32(vreinterpretq_u32_s32(vp0), vpmin), m0);
                    const uint32x4_t d1 =
                        vbicq_u32(vsubq_u32(vreinterpretq_u32_s32(vp1), vpmin), m1);
                    const uint32x4_t b0 =
                        vbslq_u32(m0, vnan_bin, neon_bin4_u32(d0, vM_lo, vM, vR_lo, vR, v1));
                    const uint32x4_t b1 =
                        vbslq_u32(m1, vnan_bin, neon_bin4_u32(d1, vM_lo, vM, vR_lo, vR, v1));
                    vst1_u8(bins + i, vmovn_u16(vcombine_u16(vmovn_u32(b0), vmovn_u32(b1))));
                }
                for (; i + 4U <= len; i += 4U) {
                    const int32x4_t vp = vld1q_s32(pm + i);
                    const uint32x4_t miss_m = vceqq_s32(vp, vmiss_sent);
                    const uint32x4_t d =
                        vbicq_u32(vsubq_u32(vreinterpretq_u32_s32(vp), vpmin), miss_m);
                    const uint32x4_t vb =
                        vbslq_u32(miss_m, vnan_bin, neon_bin4_u32(d, vM_lo, vM, vR_lo, vR, v1));
                    store_4bytes_u32(bins + i, vb);
                }
            }
#endif
            for (; i < len; ++i) {
                const std::int32_t p32 = pm[i];
                const bool miss = (p32 == kMissingProjSentinel);
                const std::uint32_t d = miss ? 0U : (static_cast<std::uint32_t>(p32) - pmin_u32);
                const std::uint8_t b = bdiv.bin_diff(d);
                bins[i] = miss ? kMissingBinSentinel : b;
            }
        }
        return;
    }

    const std::int16_t* col0 = codes + static_cast<std::size_t>(cm.fn[0]) * n_rows;
    const std::int16_t* col1 = codes + static_cast<std::size_t>(cm.fn[1]) * n_rows;
    const std::int16_t* col2 = codes + static_cast<std::size_t>(cm.fn[2]) * n_rows;
    const std::int32_t w0 = cm.w[0];
    const std::int32_t w1 = cm.w[1];
    const std::int32_t w2 = cm.w[2];
    if (cm.has_nan == 0U) {
        if (cm.k == 2U) {
            if (is_contiguous) {
                std::size_t i = 0U;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
                if (bdiv.range32 != 0U) {
                    const uint32x4_t vpmin = vdupq_n_u32(pmin_u32);
                    const uint32x2_t vM_lo = vdup_n_u32(bdiv.mul32);
                    const uint32x4_t vM = vdupq_n_u32(bdiv.mul32);
                    const uint32x2_t vR_lo = vdup_n_u32(bdiv.range32);
                    const uint32x4_t vR = vdupq_n_u32(bdiv.range32);
                    const uint32x4_t v1 = vdupq_n_u32(1U);
                    for (; i + 4U <= len; i += 4U) {
                        const std::size_t t = mb0 + i;
                        const int32x4_t x0 = vmovl_s16(vld1_s16(col0 + t));
                        const int32x4_t x1 = vmovl_s16(vld1_s16(col1 + t));
                        const int32x4_t vp = vmlaq_n_s32(vmulq_n_s32(x0, w0), x1, w1);
                        const uint32x4_t d = vsubq_u32(vreinterpretq_u32_s32(vp), vpmin);
                        store_4bytes_u32(bins + i, neon_bin4_u32(d, vM_lo, vM, vR_lo, vR, v1));
                    }
                }
#endif
                for (; i < len; ++i) {
                    const std::size_t t = mb0 + i;
                    const std::int32_t p32 = w0 * col0[t] + w1 * col1[t];
                    bins[i] = bdiv.bin_diff(static_cast<std::uint32_t>(p32) - pmin_u32);
                }
            } else {
                for (std::size_t i = 0; i < len; ++i) {
                    const std::uint32_t r = leaf_rows[mb0 + i];
                    const std::int32_t p32 = w0 * col0[r] + w1 * col1[r];
                    bins[i] = bdiv.bin_diff(static_cast<std::uint32_t>(p32) - pmin_u32);
                }
            }
        } else {
            if (is_contiguous) {
                std::size_t i = 0U;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
                if (bdiv.range32 != 0U) {
                    const uint32x4_t vpmin = vdupq_n_u32(pmin_u32);
                    const uint32x2_t vM_lo = vdup_n_u32(bdiv.mul32);
                    const uint32x4_t vM = vdupq_n_u32(bdiv.mul32);
                    const uint32x2_t vR_lo = vdup_n_u32(bdiv.range32);
                    const uint32x4_t vR = vdupq_n_u32(bdiv.range32);
                    const uint32x4_t v1 = vdupq_n_u32(1U);
                    for (; i + 4U <= len; i += 4U) {
                        const std::size_t t = mb0 + i;
                        const int32x4_t x0 = vmovl_s16(vld1_s16(col0 + t));
                        const int32x4_t x1 = vmovl_s16(vld1_s16(col1 + t));
                        const int32x4_t x2 = vmovl_s16(vld1_s16(col2 + t));
                        const int32x4_t vp =
                            vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(x0, w0), x1, w1), x2, w2);
                        const uint32x4_t d = vsubq_u32(vreinterpretq_u32_s32(vp), vpmin);
                        store_4bytes_u32(bins + i, neon_bin4_u32(d, vM_lo, vM, vR_lo, vR, v1));
                    }
                }
#endif
                for (; i < len; ++i) {
                    const std::size_t t = mb0 + i;
                    const std::int32_t p32 = w0 * col0[t] + w1 * col1[t] + w2 * col2[t];
                    bins[i] = bdiv.bin_diff(static_cast<std::uint32_t>(p32) - pmin_u32);
                }
            } else {
                for (std::size_t i = 0; i < len; ++i) {
                    const std::uint32_t r = leaf_rows[mb0 + i];
                    const std::int32_t p32 = w0 * col0[r] + w1 * col1[r] + w2 * col2[r];
                    bins[i] = bdiv.bin_diff(static_cast<std::uint32_t>(p32) - pmin_u32);
                }
            }
        }
    } else if (is_contiguous) {
        std::size_t i = 0U;
#if defined(__aarch64__) && !defined(MITER_NO_NEON)
        if (bdiv.range32 != 0U) {
            const int16x4_t vnan16 = vdup_n_s16(kQ16SignedNanCode);
            const uint32x4_t vpmin = vdupq_n_u32(pmin_u32);
            const uint32x2_t vM_lo = vdup_n_u32(bdiv.mul32);
            const uint32x4_t vM = vdupq_n_u32(bdiv.mul32);
            const uint32x2_t vR_lo = vdup_n_u32(bdiv.range32);
            const uint32x4_t vR = vdupq_n_u32(bdiv.range32);
            const uint32x4_t v1 = vdupq_n_u32(1U);
            const uint32x4_t vnan_bin = vdupq_n_u32(kMissingBinSentinel);
            for (; i + 4U <= len; i += 4U) {
                const std::size_t t = mb0 + i;
                const int16x4_t s0 = vld1_s16(col0 + t);
                const int16x4_t s1 = vld1_s16(col1 + t);
                const int16x4_t s2 = vld1_s16(col2 + t);
                const uint16x4_t m16 = vorr_u16(
                    vorr_u16(vceq_s16(s0, vnan16), vceq_s16(s1, vnan16)), vceq_s16(s2, vnan16));
                const uint32x4_t miss_m =
                    vreinterpretq_u32_s32(vmovl_s16(vreinterpret_s16_u16(m16)));
                const int32x4_t vp =
                    vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(vmovl_s16(s0), w0), vmovl_s16(s1), w1),
                                vmovl_s16(s2), w2);
                const uint32x4_t d = vbicq_u32(vsubq_u32(vreinterpretq_u32_s32(vp), vpmin), miss_m);
                const uint32x4_t vb =
                    vbslq_u32(miss_m, vnan_bin, neon_bin4_u32(d, vM_lo, vM, vR_lo, vR, v1));
                store_4bytes_u32(bins + i, vb);
            }
        }
#endif
        for (; i < len; ++i) {
            const std::size_t t = mb0 + i;
            const std::int16_t x0 = col0[t];
            const std::int16_t x1 = col1[t];
            const std::int16_t x2 = col2[t];
            const bool miss =
                (x0 == kQ16SignedNanCode) | (x1 == kQ16SignedNanCode) | (x2 == kQ16SignedNanCode);
            const std::int32_t p32 = w0 * x0 + w1 * x1 + w2 * x2;
            const std::uint32_t d = miss ? 0U : (static_cast<std::uint32_t>(p32) - pmin_u32);
            const std::uint8_t b = bdiv.bin_diff(d);
            bins[i] = miss ? kMissingBinSentinel : b;
        }
    } else {
        for (std::size_t i = 0; i < len; ++i) {
            const std::size_t idx = leaf_rows[mb0 + i];
            const std::int16_t x0 = col0[idx];
            const std::int16_t x1 = col1[idx];
            const std::int16_t x2 = col2[idx];
            const bool miss =
                (x0 == kQ16SignedNanCode) | (x1 == kQ16SignedNanCode) | (x2 == kQ16SignedNanCode);
            const std::int32_t p32 = w0 * x0 + w1 * x1 + w2 * x2;
            const std::uint32_t d = miss ? 0U : (static_cast<std::uint32_t>(p32) - pmin_u32);
            const std::uint8_t b = bdiv.bin_diff(d);
            bins[i] = miss ? kMissingBinSentinel : b;
        }
    }
}

void sym_oblique_pass2_cand(const std::int16_t* codes, std::size_t n_rows,
                            const std::uint32_t* leaf_rows, std::size_t n_root, bool is_contiguous,
                            std::size_t r0, std::size_t r1, const ObliqueCandMeta& cm,
                            std::int32_t pmin, FastDiv64 div, bool store_proj,
                            const std::int32_t* p_col, const LeafId* leaf_ids, const float* g_seq,
                            const float* h_seq, HistBin* hist_out) noexcept {
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    ObliqueFastBin bdiv;
    bdiv.init(div);
    std::uint8_t bins[kObliqueMicroBlock];
    for (std::size_t mb0 = r0; mb0 < r1; mb0 += kObliqueMicroBlock) {
        const std::size_t len = std::min(kObliqueMicroBlock, r1 - mb0);
        sym_oblique_pass2_bins(codes, n_rows, leaf_rows, is_contiguous, mb0, len, cm, pmin, bdiv,
                               store_proj, p_col, bins);
        std::size_t i = 0U;
        for (; i + 4U <= len; i += 4U) {
            const std::size_t t = mb0 + i;
            const std::size_t idx0 = static_cast<std::size_t>(leaf_ids[t]) * kStride + bins[i];
            const std::size_t idx1 =
                static_cast<std::size_t>(leaf_ids[t + 1U]) * kStride + bins[i + 1U];
            const std::size_t idx2 =
                static_cast<std::size_t>(leaf_ids[t + 2U]) * kStride + bins[i + 2U];
            const std::size_t idx3 =
                static_cast<std::size_t>(leaf_ids[t + 3U]) * kStride + bins[i + 3U];
            hist_out[idx0].g += static_cast<double>(g_seq[t]);
            hist_out[idx0].h += static_cast<double>(h_seq[t]);
            hist_out[idx0].c += 1;
            hist_out[idx1].g += static_cast<double>(g_seq[t + 1U]);
            hist_out[idx1].h += static_cast<double>(h_seq[t + 1U]);
            hist_out[idx1].c += 1;
            hist_out[idx2].g += static_cast<double>(g_seq[t + 2U]);
            hist_out[idx2].h += static_cast<double>(h_seq[t + 2U]);
            hist_out[idx2].c += 1;
            hist_out[idx3].g += static_cast<double>(g_seq[t + 3U]);
            hist_out[idx3].h += static_cast<double>(h_seq[t + 3U]);
            hist_out[idx3].c += 1;
        }
        for (; i < len; ++i) {
            const std::size_t t = mb0 + i;
            HistBin& dst = hist_out[static_cast<std::size_t>(leaf_ids[t]) * kStride + bins[i]];
            dst.g += static_cast<double>(g_seq[t]);
            dst.h += static_cast<double>(h_seq[t]);
            dst.c += 1;
        }
    }
    (void)n_root;
}

// pass2 for G candidates in one sweep over the rows: G independent histograms, each filled in row
// order exactly as sym_oblique_pass2_cand would, so the results are identical; the independent
// read-modify-write chains overlap instead of stalling on repeated bins. UnitH (every hessian is
// 1.0): the hessian sums are not accumulated; set_unit_h fills them from the counts afterwards
// (a sum of c ones in double is exactly c), so the histograms are identical.
template <std::size_t G, bool UnitH = false>
void sym_oblique_pass2_multi(const std::int16_t* codes, std::size_t n_rows,
                             const std::uint32_t* leaf_rows, std::size_t n_root, bool is_contiguous,
                             const ObliqueCandMeta* const* cms, const std::int32_t* pmins,
                             const FastDiv64* divs, bool store_proj,
                             const std::int32_t* const* p_cols, const LeafId* leaf_ids,
                             const float* g_seq, const float* h_seq,
                             HistBin* const* hists) noexcept {
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    ObliqueFastBin bdivs[G];
    for (std::size_t gi = 0; gi < G; ++gi) {
        bdivs[gi].init(divs[gi]);
    }
    std::uint8_t bins[G][kObliqueMicroBlock];
    for (std::size_t mb0 = 0; mb0 < n_root; mb0 += kObliqueMicroBlock) {
        const std::size_t len = std::min(kObliqueMicroBlock, n_root - mb0);
        for (std::size_t gi = 0; gi < G; ++gi) {
            sym_oblique_pass2_bins(codes, n_rows, leaf_rows, is_contiguous, mb0, len, *cms[gi],
                                   pmins[gi], bdivs[gi], store_proj, p_cols[gi], bins[gi]);
        }
        for (std::size_t i = 0; i < len; ++i) {
            const std::size_t t = mb0 + i;
            const std::size_t base = static_cast<std::size_t>(leaf_ids[t]) * kStride;
            const double gv = static_cast<double>(g_seq[t]);
            const double hv = UnitH ? 0.0 : static_cast<double>(h_seq[t]);
            for (std::size_t gi = 0; gi < G; ++gi) {
                HistBin& dst = hists[gi][base + bins[gi][i]];
                dst.g += gv;
                if constexpr (!UnitH) {
                    dst.h += hv;
                }
                dst.c += 1;
            }
        }
    }
}

// h = c in the leaves with rows of an oblique histogram filled with UnitH.
void set_unit_h(HistBin* hist, std::size_t n_leaves, const std::int32_t* leaf_c) noexcept {
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        if (leaf_c[l] <= 0) {
            continue;
        }
        HistBin* hb = hist + l * kStride;
        for (std::size_t b = 0; b < kStride; ++b) {
            hb[b].h = static_cast<double>(hb[b].c);
        }
    }
}

// sym_oblique_pass2_multi for 1..4 candidates (G = n), with the unit-hessian shortcut when
// unit_h.
void sym_oblique_pass2_multi_n(std::size_t n, bool unit_h, const std::int16_t* codes,
                               std::size_t n_rows, const std::uint32_t* leaf_rows,
                               std::size_t n_root, bool is_contiguous,
                               const ObliqueCandMeta* const* cms, const std::int32_t* pmins,
                               const FastDiv64* divs, bool store_proj,
                               const std::int32_t* const* p_cols, const LeafId* leaf_ids,
                               const float* g_seq, const float* h_seq, HistBin* const* hists,
                               std::size_t n_leaves, const std::int32_t* leaf_c) noexcept {
#define MITER_P2(GG, U)                                                                            \
    sym_oblique_pass2_multi<GG, U>(codes, n_rows, leaf_rows, n_root, is_contiguous, cms, pmins,    \
                                   divs, store_proj, p_cols, leaf_ids, g_seq, h_seq, hists)
    if (unit_h) {
        switch (n) {
        case 4U:
            MITER_P2(4U, true);
            break;
        case 3U:
            MITER_P2(3U, true);
            break;
        case 2U:
            MITER_P2(2U, true);
            break;
        default:
            MITER_P2(1U, true);
            break;
        }
        for (std::size_t gi = 0; gi < n; ++gi) {
            set_unit_h(hists[gi], n_leaves, leaf_c);
        }
    } else {
        switch (n) {
        case 4U:
            MITER_P2(4U, false);
            break;
        case 3U:
            MITER_P2(3U, false);
            break;
        case 2U:
            MITER_P2(2U, false);
            break;
        default:
            MITER_P2(1U, false);
            break;
        }
    }
#undef MITER_P2
}

// Integer twin of sym_oblique_pass2_multi (MITER_EXP_QHIST): the same rows and bins, each adding
// its packed word (gradient level, hessian level, 1) to one 64-bit bin.
template <std::size_t G>
void qsym_oblique_pass2_multi(const std::int16_t* codes, std::size_t n_rows,
                              const std::uint32_t* leaf_rows, std::size_t n_root,
                              bool is_contiguous, const ObliqueCandMeta* const* cms,
                              const std::int32_t* pmins, const FastDiv64* divs, bool store_proj,
                              const std::int32_t* const* p_cols, const LeafId* leaf_ids,
                              const std::uint64_t* qw, QBin* const* hists) noexcept {
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    ObliqueFastBin bdivs[G];
    for (std::size_t gi = 0; gi < G; ++gi) {
        bdivs[gi].init(divs[gi]);
    }
    std::uint8_t bins[G][kObliqueMicroBlock];
    for (std::size_t mb0 = 0; mb0 < n_root; mb0 += kObliqueMicroBlock) {
        const std::size_t len = std::min(kObliqueMicroBlock, n_root - mb0);
        for (std::size_t gi = 0; gi < G; ++gi) {
            sym_oblique_pass2_bins(codes, n_rows, leaf_rows, is_contiguous, mb0, len, *cms[gi],
                                   pmins[gi], bdivs[gi], store_proj, p_cols[gi], bins[gi]);
        }
        for (std::size_t i = 0; i < len; ++i) {
            const std::size_t t = mb0 + i;
            const std::size_t base = static_cast<std::size_t>(leaf_ids[t]) * kStride;
            const std::uint64_t w = qw[t];
            for (std::size_t gi = 0; gi < G; ++gi) {
                hists[gi][base + bins[gi][i]] += w;
            }
        }
    }
}

// Zeroes the active leaves of G packed histograms, fills them (qsym_oblique_pass2_multi) and
// writes their HistBin form into hists.
void qsym_oblique_pass2_group(std::size_t G, const std::int16_t* codes, std::size_t n_rows,
                              const std::uint32_t* leaf_rows, std::size_t n_root,
                              bool is_contiguous, const ObliqueCandMeta* const* cms,
                              const std::int32_t* pmins, const FastDiv64* divs, bool store_proj,
                              const std::int32_t* const* p_cols, const LeafId* leaf_ids,
                              const SymmetricWorkspace& sym, const std::uint64_t* qw,
                              std::size_t n_leaves, const std::int32_t* leaf_c, QBin* const* qhists,
                              HistBin* const* hists) noexcept {
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    for (std::size_t gi = 0; gi < G; ++gi) {
        for (std::size_t l = 0; l < n_leaves; ++l) {
            if (leaf_c[l] > 0) {
                std::memset(static_cast<void*>(qhists[gi] + l * kStride), 0,
                            kStride * sizeof(QBin));
            }
        }
    }
    switch (G) {
    case 4U:
        qsym_oblique_pass2_multi<4U>(codes, n_rows, leaf_rows, n_root, is_contiguous, cms, pmins,
                                     divs, store_proj, p_cols, leaf_ids, qw, qhists);
        break;
    case 3U:
        qsym_oblique_pass2_multi<3U>(codes, n_rows, leaf_rows, n_root, is_contiguous, cms, pmins,
                                     divs, store_proj, p_cols, leaf_ids, qw, qhists);
        break;
    case 2U:
        qsym_oblique_pass2_multi<2U>(codes, n_rows, leaf_rows, n_root, is_contiguous, cms, pmins,
                                     divs, store_proj, p_cols, leaf_ids, qw, qhists);
        break;
    default:
        qsym_oblique_pass2_multi<1U>(codes, n_rows, leaf_rows, n_root, is_contiguous, cms, pmins,
                                     divs, store_proj, p_cols, leaf_ids, qw, qhists);
        break;
    }
    for (std::size_t gi = 0; gi < G; ++gi) {
        qbins_to_hist(qhists[gi], hists[gi], n_leaves, kStride, leaf_c, sym);
    }
}

void scan_sym_oblique_hist_f32(const SymmetricWorkspace::HistBinF32* hist, std::size_t n_leaves,
                               const double* leaf_g, const double* leaf_h,
                               const std::int32_t* leaf_c, const double* parent_score, double lam,
                               double min_h, std::int32_t min_c, double min_gain,
                               std::int64_t pmin, std::int64_t range, bool check_nan,
                               double& best_gain, std::int64_t& best_thr, bool& best_nan_left,
                               bool& found, const double* leaf_q, const std::int64_t* qedges,
                               const UgNoise* pq, bool regq) noexcept {
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    constexpr std::size_t kT = static_cast<std::size_t>(kObliqueBins - 1);
    constexpr std::size_t kNanBin = static_cast<std::size_t>(kObliqueBins);
    SymScanAccum acc;
    acc.run_f32(hist, kStride, n_leaves, kT, kNanBin, check_nan, leaf_g, leaf_h, leaf_c,
                parent_score, lam, min_h, min_c, leaf_q, pq, regq);
    if (!check_nan) {
        int best_b = -1;
        for (int b = 0; b < kObliqueBins - 1; ++b) {
            if (!acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain && acc.totB[b] > best_gain) {
                best_gain = acc.totB[b];
                best_thr = (qedges != nullptr) ? qedges[b] : oblique_bin_threshold(pmin, range, b);
                best_b = b;
                found = true;
            }
        }
        if (best_b >= 0) {
            double total_h_all = 0.0;
            for (std::size_t l = 0; l < n_leaves; ++l) {
                total_h_all += leaf_h[l];
            }
            double cum_hl = 0.0;
            for (int b = 0; b <= best_b; ++b) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c[l] > 0) {
                        const auto& cell = hist[l * kStride + static_cast<std::size_t>(b)];
                        const double hv =
                            regq ? static_cast<double>(cell.c) : static_cast<double>(cell.h);
                        if (hv != 0.0) {
                            cum_hl += hv;
                        }
                    }
                }
            }
            best_nan_left = (cum_hl >= (total_h_all - cum_hl));
        }
    } else {
        for (int b = 0; b < kObliqueBins - 1; ++b) {
            if (!acc.badA[b] && acc.anyA[b] && acc.totA[b] > min_gain && acc.totA[b] > best_gain) {
                best_gain = acc.totA[b];
                best_thr = (qedges != nullptr) ? qedges[b] : oblique_bin_threshold(pmin, range, b);
                best_nan_left = true;
                found = true;
            }
            if (!acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain && acc.totB[b] > best_gain) {
                best_gain = acc.totB[b];
                best_thr = (qedges != nullptr) ? qedges[b] : oblique_bin_threshold(pmin, range, b);
                best_nan_left = false;
                found = true;
            }
        }
        if (!acc.badB[kT] && acc.anyB[kT] && acc.totB[kT] > min_gain && acc.totB[kT] > best_gain) {
            best_gain = acc.totB[kT];
            best_thr = pmin + range;
            best_nan_left = false;
            found = true;
        }
    }
}

void scan_sym_oblique_hist(const HistBin* hist, std::size_t n_leaves, const double* leaf_g,
                           const double* leaf_h, const std::int32_t* leaf_c,
                           const double* parent_score, double lam, double min_h, std::int32_t min_c,
                           double min_gain, std::int64_t pmin, std::int64_t range, bool check_nan,
                           double& best_gain, std::int64_t& best_thr, bool& best_nan_left,
                           bool& found, const HistBin* qh = nullptr, const double* leaf_q = nullptr,
                           const std::int64_t* qedges = nullptr, const UgNoise* pq = nullptr,
                           bool regq = false) noexcept {
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    constexpr std::size_t kT = static_cast<std::size_t>(kObliqueBins - 1);
    constexpr std::size_t kNanBin = static_cast<std::size_t>(kObliqueBins);
    SymScanAccum acc;
    acc.run(hist, kStride, n_leaves, kT, kNanBin, check_nan, leaf_g, leaf_h, leaf_c, parent_score,
            lam, min_h, min_c, qh, leaf_q, pq, regq);

    if (!check_nan) {
        int best_b = -1;
        for (int b = 0; b < kObliqueBins - 1; ++b) {
            if (!acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain && acc.totB[b] > best_gain) {
                best_gain = acc.totB[b];
                best_thr = (qedges != nullptr) ? qedges[b] : oblique_bin_threshold(pmin, range, b);
                best_b = b;
                found = true;
            }
        }
        if (best_b >= 0) {
            double total_h_all = 0.0;
            for (std::size_t l = 0; l < n_leaves; ++l) {
                total_h_all += leaf_h[l];
            }
            double cum_hl = 0.0;
            for (int b = 0; b <= best_b; ++b) {
                for (std::size_t l = 0; l < n_leaves; ++l) {
                    if (leaf_c[l] > 0) {
                        const HistBin& cell = hist[l * kStride + static_cast<std::size_t>(b)];
                        const double hv = regq ? static_cast<double>(cell.c) : cell.h;
                        if (hv != 0.0) {
                            cum_hl += hv;
                        }
                    }
                }
            }
            best_nan_left = (cum_hl >= (total_h_all - cum_hl));
        }
    } else {
        for (int b = 0; b < kObliqueBins - 1; ++b) {
            if (!acc.badA[b] && acc.anyA[b] && acc.totA[b] > min_gain && acc.totA[b] > best_gain) {
                best_gain = acc.totA[b];
                best_thr = (qedges != nullptr) ? qedges[b] : oblique_bin_threshold(pmin, range, b);
                best_nan_left = true;
                found = true;
            }
            if (!acc.badB[b] && acc.anyB[b] && acc.totB[b] > min_gain && acc.totB[b] > best_gain) {
                best_gain = acc.totB[b];
                best_thr = (qedges != nullptr) ? qedges[b] : oblique_bin_threshold(pmin, range, b);
                best_nan_left = false;
                found = true;
            }
        }
        if (!acc.badB[kT] && acc.anyB[kT] && acc.totB[kT] > min_gain && acc.totB[kT] > best_gain) {
            best_gain = acc.totB[kT];
            best_thr = pmin + range;
            best_nan_left = false;
            found = true;
        }
    }
}

// Projections w0*x0 + w1*x1 + w2*x2 of rows [c0, c1) into out (INT32_MIN where a code is missing),
// with their min and max over the valid rows (INT32_MAX / INT32_MIN when none). A separate function
// so the loop's min/max reductions are recognized and vectorized.
void project3_i32(const std::int16_t* x0, const std::int16_t* x1, const std::int16_t* x2,
                  std::int32_t w0, std::int32_t w1, std::int32_t w2, std::size_t c0, std::size_t c1,
                  std::int32_t* out, std::int32_t& lo_out, std::int32_t& hi_out) noexcept {
    constexpr std::int32_t kLo = std::numeric_limits<std::int32_t>::max();
    constexpr std::int32_t kHi = std::numeric_limits<std::int32_t>::min();
    std::int32_t lo = kLo;
    std::int32_t hi = kHi;
    for (std::size_t i = c0; i < c1; ++i) {
        const std::int16_t a = x0[i];
        const std::int16_t b = x1[i];
        const std::int16_t c = x2[i];
        const bool missing =
            (a == kQ16SignedNanCode) | (b == kQ16SignedNanCode) | (c == kQ16SignedNanCode);
        const std::int32_t p = w0 * a + w1 * b + w2 * c;
        out[i] = missing ? kHi : p;
        lo = std::min(lo, missing ? kLo : p);
        hi = std::max(hi, missing ? kHi : p);
    }
    lo_out = lo;
    hi_out = hi;
}

// Row of the t-th sample: one row from each block of stride rows, at a fixed pseudo-random offset
// (a hash of the block number), so the sample cannot follow a period of the row order (E19b).
inline std::size_t sample_row_index(std::size_t t, std::size_t stride, std::size_t n) noexcept {
    const std::size_t base = t * stride;
    if (stride <= 1U) {
        return base;
    }
    const std::size_t span = std::min(stride, n - base);
    const std::uint64_t h = (static_cast<std::uint64_t>(t) * 0x9e3779b97f4a7c15ULL) >> 32U;
    return base + static_cast<std::size_t>(h % span);
}

} // namespace

ObliqueSplitCandidate
find_sym_oblique_split(const Dataset& ds, const std::uint32_t* leaf_rows, std::size_t n_root,
                       bool is_contiguous, const LeafId* leaf_ids, std::size_t n_leaves,
                       const float* g_seq, const float* h_seq, const double* leaf_g,
                       const double* leaf_h, const std::int32_t* leaf_c, const double* parent_score,
                       std::size_t tree_index, int level, const Params& params,
                       ObliqueScratch& scratch, SymmetricWorkspace& sym,
                       const std::int16_t* codes_override, std::size_t n_rows_override,
                       std::size_t depth_limit, std::size_t n_small,
                       const std::uint8_t* small_bit) noexcept {
    ObliqueSplitCandidate best;
    const std::size_t p_elig = scratch.eligible_features.size();
    if (params.m_mult <= 0 || p_elig < 2U || scratch.cur_m == 0U || n_root < 2U) {
        return best;
    }

    const std::size_t m = scratch.cur_m;
    // codes_override: a column-major code matrix of exactly the rows searched (the sampled path's
    // materialized sample), so the search reads contiguous columns instead of gathering by row.
    const std::size_t n_rows = (codes_override != nullptr) ? n_rows_override : ds.n_rows();
    const std::int16_t* codes =
        (codes_override != nullptr) ? codes_override : ds.codes_col_major().data();

    std::uint32_t picked[kObliqueMaxK] = {};
    double raw_w[kObliqueMaxK] = {};
    std::int16_t wq[kObliqueMaxK] = {};
    bool all_k_le3 = true;
    bool any_has_nan = false;
    std::size_t n_used = 0U;

    // MITER_EXP_FAST=oblpool / oblsmart: per-tree binned oblique projection pool + 4-way hist &
    // subtraction across all levels. At level == 0, project and bin each of the m candidates once
    // on the n_rows unique rows (deduplicating MCR6 C channels automatically!).
    const bool obl_pool_mode = exp_fast::cfg().oblpool && sym.ucfg.mode > 0 &&
                               codes_override == nullptr &&
                               !(exp_fast::cfg().rawfast && sym.raw_probe) &&
                               (sym.ug_skip_q || sym.regq_active) && !sym.brd.obltop;
    const bool obl_r4_reuse =
        exp_fast::cfg().oblr4 && obl_pool_mode && level == 0 && !sym.maxt_in_cal &&
        !sym.raw_probe && sym.obl_pool_valid_across &&
        !sym.obl_pool_cands.empty() && sym.obl_pool_codes.size() == sym.obl_pool_cands.size() * n_rows &&
        tree_index > sym.obl_pool_tree && (tree_index < sym.obl_pool_tree + 4U);
    const bool obl_smart_mode =
        exp_fast::cfg().oblsmart && obl_pool_mode && tree_index >= 3U && p_elig > 20U &&
        sym.obl_feat_gain.size() >= p_elig;
    std::vector<double> smart_cum;
    if (obl_smart_mode && level == 0) {
        smart_cum.resize(p_elig);
        double gsum = 0.0;
        for (std::size_t e = 0; e < p_elig; ++e) {
            gsum += sym.obl_feat_gain[e];
        }
        const double eps = std::max(gsum / static_cast<double>(p_elig), 1e-6);
        double acc = 0.0;
        for (std::size_t e = 0; e < p_elig; ++e) {
            acc += sym.obl_feat_gain[e] + eps;
            smart_cum[e] = acc;
        }
    }
    if (obl_pool_mode && (level > 0 || obl_r4_reuse) && (sym.obl_pool_ready || obl_r4_reuse)) {
        sym.obl_pool_ready = true;
        // Reuse the pool built at level 0 of this tree (or within 4 trees under oblr4).
        const double lam = params.lambda_l2;
        const double min_h = params.min_sum_hessian_in_leaf;
        const std::int32_t min_c = params.min_data_in_leaf;
        const double min_gain = params.min_gain_to_split;
        const int n_threads =
            std::min(resolve_num_threads(params.n_jobs), static_cast<int>(sym.max_threads));
        constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
        const std::size_t hist_cap = sym.max_level_leaves * kStride;
        const std::size_t prev_cap = sym.max_prev_leaves * kStride;
        const std::size_t m_pool = sym.obl_pool_cands.size();
        const UgNoise pq_lv = ug_noise_of(sym);
        const UgNoise* pq = (pq_lv.phi != nullptr) ? &pq_lv : nullptr;
        const double* leaf_q = sym.ug_leaf_q;
        std::vector<ObliqueSplitCandidate> cands(m_pool);
        const std::size_t n_groups = (m_pool + 3U) / 4U;
        const bool par = (n_threads > 1) && (m_pool >= 2U) && (n_root * m_pool >= 32768U);
        const bool use_sub_cfg = sym.obl_pool_use_sub && small_bit != nullptr && depth_limit > 0U &&
                                 (level > 0 || !obl_r4_reuse ||
                                  (sym.max_prev_leaves > 0U && depth_limit > 1U &&
                                   sym.obl_pool_prev.size() ==
                                       m_pool * sym.max_prev_leaves * kStride));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads) if (par)
#endif
        for (std::ptrdiff_t g_s = 0; g_s < static_cast<std::ptrdiff_t>(n_groups); ++g_s) {
            const auto gidx = static_cast<std::size_t>(g_s);
#ifdef _OPENMP
            const auto tid = par ? static_cast<std::size_t>(omp_get_thread_num()) : 0U;
#else
            const std::size_t tid = 0U;
#endif
            const std::size_t j0 = gidx * 4U;
            const std::size_t len = std::min<std::size_t>(4U, m_pool - j0);
            const std::uint8_t* cols[4] = {};
            std::size_t strides[4] = {};
            HistBin* hist_fs[4] = {};
            HistBin* prev_fs[4] = {};
            std::size_t active_map[4] = {};
            std::size_t n_act = 0U;
            for (std::size_t gi = 0; gi < len; ++gi) {
                const std::size_t j = j0 + gi;
                if (sym.obl_pool_cands[j].k < 2U) {
                    continue;
                }
                cols[n_act] = sym.obl_pool_codes.data() + j * n_rows;
                strides[n_act] = kStride;
                hist_fs[n_act] = sym.obl_pool_hists.data() + (tid * 4U + n_act) * hist_cap;
                prev_fs[n_act] = use_sub_cfg ? (sym.obl_pool_prev.data() + j * prev_cap) : nullptr;
                active_map[n_act] = j;
                ++n_act;
            }
            if (n_act == 0U) {
                continue;
            }
            const bool direct_f32 =
                exp_fast::cfg().light && sym.f32hist_active && !sym.q_int &&
                !sym.obl_pool_hists_f32.empty() && (!sym.unit_h || sym.regq_active) &&
                sym.obl_pool_hists_f32.size() >= sym.obl_pool_hists.size() &&
                (!use_sub_cfg || sym.obl_pool_prev_f32.size() >= sym.obl_pool_prev.size()) &&
                (sym.regq_active || (sym.ucfg.mode > 0 && sym.ug_skip_q && pq != nullptr &&
                                     !pq->welch && pq->q_raw_h && pq->phi != nullptr &&
                                     pq->sh_r > 0.0));
            build_obl_pool_hist_group(n_act, cols, strides, hist_fs, prev_fs, leaf_rows, n_root,
                                      is_contiguous, leaf_ids, g_seq, h_seq,
                                      static_cast<std::size_t>(level), depth_limit, n_leaves,
                                      n_small, small_bit, sym, leaf_c, use_sub_cfg,
                                      sym.regq_active, direct_f32);
            for (std::size_t ai = 0; ai < n_act; ++ai) {
                const std::size_t j = active_map[ai];
                const auto& pc = sym.obl_pool_cands[j];
                double cg = -std::numeric_limits<double>::infinity();
                std::int64_t thr = 0;
                bool nl = true;
                bool found = false;
                const bool use_qe = sym.obl_qbins || sym.brd.obl;
                if (direct_f32) {
                    const auto* f32h = sym.obl_pool_hists_f32.data() +
                                       (hist_fs[ai] - sym.obl_pool_hists.data());
                    scan_sym_oblique_hist_f32(f32h, n_leaves, leaf_g, leaf_h, leaf_c, parent_score,
                                              lam, min_h, min_c, min_gain, pc.pmin, pc.range,
                                              pc.has_nan, cg, thr, nl, found, leaf_q,
                                              use_qe ? pc.qe : nullptr, pq, sym.regq_active);
                } else {
                    scan_sym_oblique_hist(hist_fs[ai], n_leaves, leaf_g, leaf_h, leaf_c,
                                          parent_score, lam, min_h, min_c, min_gain, pc.pmin,
                                          pc.range, pc.has_nan, cg, thr, nl, found, nullptr, leaf_q,
                                          use_qe ? pc.qe : nullptr, pq, sym.regq_active);
                }
                if (found) {
                    ObliqueSplitCandidate& cand = cands[j];
                    cand.gain = cg;
                    cand.k = pc.k;
                    for (std::uint8_t q = 0; q < pc.k; ++q) {
                        cand.features[q] = pc.features[q];
                        cand.num_indices[q] = pc.num_indices[q];
                        cand.weights[q] = pc.weights[q];
                        cand.fill[q] = pc.fill[q];
                    }
                    cand.threshold = thr;
                    cand.nan_go_left = nl;
                    cand.valid = true;
                    cand.n_cuts = pc.n_cuts;
                    cand.nan_fill = pc.nan_fill;
                    cand.fine = pc.fine;
                }
            }
        }
        for (std::size_t j = 0; j < m_pool; ++j) {
            if (cands[j].valid && cands[j].gain > best.gain) {
                best = cands[j];
            }
        }
        return best;
    }
    if (obl_pool_mode && level == 0) {
        sym.obl_pool_ready = false;
    }

    // MITER_EXP_OBLW=w: cumulative history weights (s_f + 1) over the eligible features.
    const bool oblw_w = (sym.oblw & 1) != 0 && sym.oblw_score.size() >= ds.n_features();
    const bool oblw_g = (sym.oblw & 2) != 0;
    std::vector<double> oblw_cum;
    if (oblw_w) {
        oblw_cum.resize(p_elig);
        double acc = 0.0;
        for (std::size_t e = 0; e < p_elig; ++e) {
            acc += sym.oblw_score[scratch.eligible_features[e]] + 1.0;
            oblw_cum[e] = acc;
        }
    }
    std::vector<double> oblw_leaf;
    if (oblw_g) {
        // per leaf: H, G, Hx[3], Gx[3], Hxx[3x3]
        oblw_leaf.assign(n_leaves * 17U, 0.0);
    }

    for (std::size_t j = 0; j < m; ++j) {
        CounterRng rng(params.random_state, static_cast<std::uint64_t>(tree_index),
                       static_cast<std::uint64_t>(level), static_cast<std::uint64_t>(j), 0ULL);
        int k =
            (params.k_proj > 0) ? params.k_proj : static_cast<int>(2U + (rng.next_u64() & 1ULL));
        k = std::min(k, static_cast<int>(p_elig));
        k = std::min(k, kObliqueMaxK);
        if (k < 2) {
            scratch.cand_k[j] = 0U;
            scratch.cand_meta[j].k = 0U;
            continue;
        }
        if (k > 3) {
            all_k_le3 = false;
        }
        if (obl_smart_mode && j >= (m / 2U)) {
            const double tot = smart_cum[p_elig - 1U];
            for (int q = 0; q < k; ++q) {
                std::uint32_t e = 0U;
                for (int tries = 0; tries < 64; ++tries) {
                    const double u = rng.next_uniform01() * tot;
                    e = static_cast<std::uint32_t>(
                        std::upper_bound(smart_cum.begin(), smart_cum.end(), u) -
                        smart_cum.begin());
                    e = std::min<std::uint32_t>(e, static_cast<std::uint32_t>(p_elig - 1U));
                    bool dup = false;
                    for (int r = 0; r < q; ++r) {
                        dup = dup || picked[r] == e;
                    }
                    if (!dup) {
                        break;
                    }
                }
                picked[q] = e;
            }
            bool distinct = true;
            for (int q = 1; q < k; ++q) {
                for (int r = 0; r < q; ++r) {
                    distinct = distinct && picked[q] != picked[r];
                }
            }
            if (!distinct) {
                rng.sample_k_distinct(p_elig, static_cast<std::size_t>(k), picked);
            }
        } else if (oblw_w) {
            const double tot = oblw_cum[p_elig - 1U];
            for (int q = 0; q < k; ++q) {
                std::uint32_t e = 0U;
                for (int tries = 0; tries < 64; ++tries) {
                    const double u = rng.next_uniform01() * tot;
                    e = static_cast<std::uint32_t>(
                        std::upper_bound(oblw_cum.begin(), oblw_cum.end(), u) - oblw_cum.begin());
                    e = std::min<std::uint32_t>(e, static_cast<std::uint32_t>(p_elig - 1U));
                    bool dup = false;
                    for (int r = 0; r < q; ++r) {
                        dup = dup || picked[r] == e;
                    }
                    if (!dup) {
                        break;
                    }
                }
                picked[q] = e;
            }
            bool distinct = true;
            for (int q = 1; q < k; ++q) {
                for (int r = 0; r < q; ++r) {
                    distinct = distinct && picked[q] != picked[r];
                }
            }
            if (!distinct) {
                rng.sample_k_distinct(p_elig, static_cast<std::size_t>(k), picked);
            }
        } else {
            rng.sample_k_distinct(p_elig, static_cast<std::size_t>(k), picked);
        }
        if (!scratch.separate_dual_pairs(picked, static_cast<std::size_t>(k), p_elig, rng)) {
            scratch.cand_k[j] = 0U;
            scratch.cand_meta[j].k = 0U;
            continue;
        }
        for (int q = 0; q < k; ++q) {
            raw_w[q] = rng.next_normal();
        }
        if (oblw_g && k <= 3) {
            // One Newton step on the chosen columns, within the level's leaves (hessian-weighted
            // least squares of -g / h on the codes): w = A^-1 b. Falls back to the random weights
            // when A is singular (a column constant within every leaf).
            const std::int16_t* colq[3] = {};
            for (int q = 0; q < k; ++q) {
                colq[q] =
                    codes +
                    static_cast<std::size_t>(scratch.eligible_num_indices[picked[q]]) * n_rows;
            }
            std::fill(oblw_leaf.begin(), oblw_leaf.end(), 0.0);
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::size_t idx = is_contiguous ? t : leaf_rows[t];
                double x[3] = {0.0, 0.0, 0.0};
                bool miss = false;
                for (int q = 0; q < k; ++q) {
                    const std::int16_t c = colq[q][idx];
                    miss = miss || (c == kQ16SignedNanCode);
                    x[q] = static_cast<double>(c);
                }
                if (miss) {
                    continue;
                }
                const double hh = static_cast<double>(h_seq[t]);
                const double gg = static_cast<double>(g_seq[t]);
                double* L = oblw_leaf.data() + static_cast<std::size_t>(leaf_ids[t]) * 17U;
                L[0] += hh;
                L[1] += gg;
                for (int q = 0; q < k; ++q) {
                    L[2 + q] += hh * x[q];
                    L[5 + q] += gg * x[q];
                    for (int r = 0; r < k; ++r) {
                        L[8 + 3 * q + r] += hh * x[q] * x[r];
                    }
                }
            }
            double A[3][3] = {};
            double b[3] = {};
            for (std::size_t l = 0; l < n_leaves; ++l) {
                const double* L = oblw_leaf.data() + l * 17U;
                if (!(L[0] > 0.0)) {
                    continue;
                }
                for (int q = 0; q < k; ++q) {
                    b[q] -= L[5 + q] - L[2 + q] * L[1] / L[0];
                    for (int r = 0; r < k; ++r) {
                        A[q][r] += L[8 + 3 * q + r] - L[2 + q] * L[2 + r] / L[0];
                    }
                }
            }
            double sol[3] = {0.0, 0.0, 0.0};
            bool ok = false;
            if (k == 2) {
                const double det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
                const double sc = A[0][0] * A[1][1];
                if (sc > 0.0 && std::abs(det) > 1e-12 * sc) {
                    sol[0] = (A[1][1] * b[0] - A[0][1] * b[1]) / det;
                    sol[1] = (A[0][0] * b[1] - A[1][0] * b[0]) / det;
                    ok = true;
                }
            } else {
                const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                                   A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                                   A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
                const double sc = A[0][0] * A[1][1] * A[2][2];
                if (sc > 0.0 && std::abs(det) > 1e-12 * sc) {
                    double C[3][3];
                    for (int q = 0; q < 3; ++q) {
                        for (int r = 0; r < 3; ++r) {
                            const int q1 = (q + 1) % 3;
                            const int q2 = (q + 2) % 3;
                            const int r1 = (r + 1) % 3;
                            const int r2 = (r + 2) % 3;
                            C[r][q] = A[q1][r1] * A[q2][r2] - A[q1][r2] * A[q2][r1];
                        }
                    }
                    for (int q = 0; q < 3; ++q) {
                        sol[q] = (C[q][0] * b[0] + C[q][1] * b[1] + C[q][2] * b[2]) / det;
                    }
                    ok = true;
                }
            }
            if (ok && std::isfinite(sol[0]) && std::isfinite(sol[1]) && std::isfinite(sol[2])) {
                for (int q = 0; q < k; ++q) {
                    raw_w[q] = sol[q];
                }
            }
        }
        if (sym.brd.obl) {
            // MITER_EXP_BRD=obl: whiten u in the unit-SD space of the picked codes, then move
            // the direction to the code scale (w_q / sd_q; exp_obl.hpp).
            double R[9];
            double sd_k[3];
            bool ok_sd = k <= 3;
            for (int q = 0; q < k && ok_sd; ++q) {
                const std::uint32_t fa = scratch.eligible_num_indices[picked[q]];
                sd_k[q] = sym.obl_wh.sd[fa];
                ok_sd = sym.obl_wh.sd[fa] > 0.0;
                for (int r = 0; r < k && ok_sd; ++r) {
                    R[q * k + r] = sym.obl_wh.corr_of(fa, scratch.eligible_num_indices[picked[r]]);
                }
            }
            if (!ok_sd) {
                scratch.cand_k[j] = 0U;
                scratch.cand_meta[j].k = 0U;
                continue;
            }
            double cw[3];
            exp_obl::code_weights(R, raw_w, k, sd_k, cw);
            for (int q = 0; q < k; ++q) {
                raw_w[q] = cw[q];
            }
        }
        if (!quantize_oblique_weights(raw_w, k, wq)) {
            scratch.cand_k[j] = 0U;
            scratch.cand_meta[j].k = 0U;
            continue;
        }
        scratch.cand_k[j] = static_cast<std::uint8_t>(k);
        std::uint8_t has_nan = 0U;
        for (int q = 0; q < k; ++q) {
            const std::uint32_t elig_idx = picked[q];
            const std::uint32_t num_idx = scratch.eligible_num_indices[elig_idx];
            scratch.cand_num_idx[j * kObliqueMaxK + q] = num_idx;
            scratch.cand_feat[j * kObliqueMaxK + q] = scratch.eligible_features[elig_idx];
            scratch.cand_w[j * kObliqueMaxK + q] = wq[q];
            has_nan |= scratch.num_has_nan[num_idx];
        }
        scratch.cand_has_nan[j] = has_nan;
        if (has_nan != 0U) {
            any_has_nan = true;
        }
        if (k <= 3) {
            ObliqueCandMeta& cm = scratch.cand_meta[j];
            cm.k = static_cast<std::uint8_t>(k);
            cm.has_nan = has_nan;
            cm.fn[0] = scratch.cand_num_idx[j * kObliqueMaxK + 0U];
            cm.fn[1] = scratch.cand_num_idx[j * kObliqueMaxK + 1U];
            cm.fn[2] = (k == 3) ? scratch.cand_num_idx[j * kObliqueMaxK + 2U] : cm.fn[0];
            cm.w[0] = wq[0];
            cm.w[1] = wq[1];
            cm.w[2] = (k == 3) ? wq[2] : static_cast<std::int16_t>(0);
            for (int q = 0; q < k; ++q) {
                const std::uint32_t nf = cm.fn[q];
                std::int32_t u = scratch.num_to_used[nf];
                if (u < 0) {
                    u = static_cast<std::int32_t>(n_used);
                    scratch.num_to_used[nf] = u;
                    scratch.used_num_feats[n_used++] = nf;
                }
                cm.uf[q] = static_cast<std::uint16_t>(u);
            }
            if (k == 2) {
                cm.uf[2] = cm.uf[0];
            }
        }
    }
    for (std::size_t u = 0; u < n_used; ++u) {
        scratch.num_to_used[scratch.used_num_feats[u]] = -1;
    }

    const double lam = params.lambda_l2;
    const double min_h = params.min_sum_hessian_in_leaf;
    const std::int32_t min_c = params.min_data_in_leaf;
    const double min_gain = params.min_gain_to_split;
    const int n_threads =
        std::min(resolve_num_threads(params.n_jobs), static_cast<int>(sym.max_threads));
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    const std::size_t hist_elems = n_leaves * kStride;

    // MITER_EXP_BRD=oblfine: a k <= 3 candidate whose inputs all have fine codes projects on them
    // (the dual copies are out of the pool, so every candidate does); fcol = their columns.
    const bool fine = sym.brd.oblfine && codes_override == nullptr && ds.fine_codes() != nullptr;
    const auto fine_ok_for = [fine, &ds, n_rows](const std::uint32_t* fn, std::uint8_t k,
                                                 const std::int32_t** fcol) noexcept {
        if (!fine || k > 3U) {
            return false;
        }
        for (std::uint8_t q = 0; q < k; ++q) {
            if (fn[q] >= ds.n_fine_cols()) {
                return false;
            }
            fcol[q] = ds.fine_codes() + static_cast<std::size_t>(fn[q]) * n_rows;
        }
        if (k == 2U) {
            fcol[2] = fcol[0];
        }
        return true;
    };

    if (obl_pool_mode && level == 0 && all_k_le3) {
        if (sym.maxt_in_cal || sym.raw_probe) {
            sym.obl_pool_valid_across = false;
        }
        constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
        const std::size_t hist_cap = sym.max_level_leaves * kStride;
        const std::size_t prev_cap = sym.max_prev_leaves * kStride;
        const std::size_t max_sub_bytes = std::size_t{64} << 20U;
        const bool can_sub =
            (sym.max_prev_leaves > 0U) && (depth_limit > 1U) && (small_bit != nullptr) &&
            (m * prev_cap * sizeof(HistBin) <= max_sub_bytes);
        sym.obl_pool_cands.assign(m, SymmetricWorkspace::OblPoolCand{});
        sym.obl_pool_codes.resize(m * n_rows);
        sym.obl_pool_hists.resize(sym.max_threads * 4U * hist_cap);
        if (exp_fast::cfg().f32hist) {
            sym.obl_pool_hists_f32.resize(sym.obl_pool_hists.size());
        }
        if (can_sub) {
            sym.obl_pool_prev.resize(m * prev_cap);
            if (exp_fast::cfg().f32hist) {
                sym.obl_pool_prev_f32.resize(sym.obl_pool_prev.size());
            }
        }
        sym.obl_pool_use_sub = can_sub;
        const bool use_qe = sym.obl_qbins || sym.brd.obl;
#ifdef _OPENMP
        const int nt = ((n_threads > 1) && (m >= 2U) && (n_rows * m >= 32768U)) ? n_threads : 1;
#else
        const int nt = 1;
#endif
        constexpr std::int64_t kMissing = std::numeric_limits<std::int64_t>::min();
        const std::size_t proj_stride = sym.ug_proj.size() / sym.max_threads;
        const std::size_t qb_stride = sym.qb_buf.size() / (3U * sym.max_threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
#endif
        for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(m); ++js) {
            const auto j = static_cast<std::size_t>(js);
            const std::uint8_t k = scratch.cand_k[j];
            if (k < 2U) {
                continue;
            }
#ifdef _OPENMP
            const auto tid = (nt > 1) ? static_cast<std::size_t>(omp_get_thread_num()) : 0U;
#else
            const std::size_t tid = 0U;
#endif
            const std::uint32_t* fn = scratch.cand_num_idx.data() + j * kObliqueMaxK;
            const std::uint32_t* fg = scratch.cand_feat.data() + j * kObliqueMaxK;
            const std::int16_t* w = scratch.cand_w.data() + j * kObliqueMaxK;
            const bool nanfill = sym.brd.oblnan0;
            const std::int16_t* col[kObliqueMaxK] = {};
            std::int16_t fq[kObliqueMaxK] = {};
            for (std::uint8_t q = 0; q < k; ++q) {
                col[q] = codes + static_cast<std::size_t>(fn[q]) * n_rows;
                fq[q] = nanfill ? sym.obl_wh.nan_fill(fn[q]) : std::int16_t{0};
            }
            const std::int32_t* fcol[3] = {};
            const bool fine_c = fine_ok_for(fn, k, fcol);
            std::int64_t* proj = sym.ug_proj.data() + tid * proj_stride;
            std::int64_t pmin = std::numeric_limits<std::int64_t>::max();
            std::int64_t pmax = std::numeric_limits<std::int64_t>::min();
            std::size_t vcnt = 0U;
            // Project n_rows unique rows ONCE (deduplicates MCR6 C channels automatically!).
            for (std::size_t idx = 0; idx < n_rows; ++idx) {
                std::int64_t acc = 0;
                bool miss = false;
                if (fine_c) {
                    const std::int32_t cs[3] = {fcol[0][idx], fcol[1][idx],
                                                (k == 3U) ? fcol[2][idx] : std::int32_t{0}};
                    miss = !oblique_fine_project(cs, w, fq, k, nanfill, acc);
                } else if (nanfill) {
                    std::uint8_t nn = 0U;
                    for (std::uint8_t q = 0; q < k; ++q) {
                        std::int16_t c = col[q][idx];
                        if (c == kQ16SignedNanCode) {
                            ++nn;
                            c = fq[q];
                        }
                        acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                    }
                    miss = nn == k;
                } else {
                    for (std::uint8_t q = 0; q < k; ++q) {
                        const std::int16_t c = col[q][idx];
                        miss = miss || (c == kQ16SignedNanCode);
                        acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                    }
                }
                if (miss) {
                    proj[idx] = kMissing;
                } else {
                    proj[idx] = acc;
                    pmin = std::min(pmin, acc);
                    pmax = std::max(pmax, acc);
                    ++vcnt;
                }
            }
            const bool has_nan = (vcnt < n_rows);
            if (vcnt < 1U || (pmin >= pmax && !has_nan)) {
                continue;
            }
            auto& pc = sym.obl_pool_cands[j];
            pc.k = k;
            for (std::uint8_t q = 0; q < k; ++q) {
                pc.features[q] = fg[q];
                pc.num_indices[q] = fn[q];
                pc.weights[q] = w[q];
                pc.fill[q] = fq[q];
            }
            pc.nan_fill = nanfill;
            pc.fine = fine_c;
            pc.pmin = pmin;
            pc.range = pmax - pmin + 1;
            pc.has_nan = has_nan;
            if (use_qe) {
                std::int64_t* vals = sym.qb_buf.data() + tid * 3U * qb_stride;
                std::size_t nv = 0U;
                if (sym.brd.obl && sym.brd.obledge && vcnt > exp_obl::kEdgeSample) {
                    const std::size_t sstride =
                        (vcnt + exp_obl::kEdgeSample - 1U) / exp_obl::kEdgeSample;
                    std::size_t iv = 0U;
                    for (std::size_t idx = 0; idx < n_rows; ++idx) {
                        const std::int64_t pv = proj[idx];
                        if (pv != kMissing) {
                            if (iv % sstride == 0U) {
                                vals[nv++] = pv;
                            }
                            ++iv;
                        }
                    }
                } else {
                    for (std::size_t idx = 0; idx < n_rows; ++idx) {
                        if (proj[idx] != kMissing) {
                            vals[nv++] = proj[idx];
                        }
                    }
                }
                if (sym.brd.obl) {
                    pc.n_cuts = static_cast<std::uint32_t>(exp_obl::obl_hybrid_edges_unsorted(
                        vals, vals + qb_stride, nv, pmin, pmax, pc.qe, kObliqueBins));
                } else {
                    oblique_equal_count_edges_unsorted(vals, vals + qb_stride, nv, pmin, pmax,
                                                       pmax + 1, pc.qe);
                    pc.qe[kObliqueBins - 1] = pmax + 1;
                }
            }
            std::uint8_t* dst = sym.obl_pool_codes.data() + j * n_rows;
            if (use_qe) {
                const std::int64_t* qe = pc.qe;
                for (std::size_t idx = 0; idx < n_rows; ++idx) {
                    const std::int64_t pv = proj[idx];
                    dst[idx] = (pv == kMissing) ? kMissingBinSentinel
                                                : oblique_qbin_index64(qe, pv);
                }
            } else {
                FastDiv64 div;
                div.prepare(static_cast<std::uint64_t>(pc.range));
                for (std::size_t idx = 0; idx < n_rows; ++idx) {
                    const std::int64_t pv = proj[idx];
                    dst[idx] = (pv == kMissing)
                                   ? kMissingBinSentinel
                                   : static_cast<std::uint8_t>(div.div(
                                         static_cast<std::uint64_t>(pv - pmin) *
                                         static_cast<std::uint64_t>(kObliqueBins)));
                }
            }
        }
        sym.obl_pool_ready = true;
        if (exp_fast::cfg().oblr4 && !sym.maxt_in_cal && !sym.raw_probe) {
            sym.obl_pool_tree = tree_index;
            sym.obl_pool_valid_across = true;
        }
        const UgNoise pq_lv = ug_noise_of(sym);
        const UgNoise* pq = (pq_lv.phi != nullptr) ? &pq_lv : nullptr;
        const double* leaf_q = sym.ug_leaf_q;
        std::vector<ObliqueSplitCandidate> cands(m);
        const std::size_t n_groups = (m + 3U) / 4U;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
#endif
        for (std::ptrdiff_t g_s = 0; g_s < static_cast<std::ptrdiff_t>(n_groups); ++g_s) {
            const auto gidx = static_cast<std::size_t>(g_s);
#ifdef _OPENMP
            const auto tid = (nt > 1) ? static_cast<std::size_t>(omp_get_thread_num()) : 0U;
#else
            const std::size_t tid = 0U;
#endif
            const std::size_t j0 = gidx * 4U;
            const std::size_t len = std::min<std::size_t>(4U, m - j0);
            const std::uint8_t* cols[4] = {};
            std::size_t strides[4] = {};
            HistBin* hist_fs[4] = {};
            HistBin* prev_fs[4] = {};
            std::size_t active_map[4] = {};
            std::size_t n_act = 0U;
            for (std::size_t gi = 0; gi < len; ++gi) {
                const std::size_t j = j0 + gi;
                if (sym.obl_pool_cands[j].k < 2U) {
                    continue;
                }
                cols[n_act] = sym.obl_pool_codes.data() + j * n_rows;
                strides[n_act] = kStride;
                hist_fs[n_act] = sym.obl_pool_hists.data() + (tid * 4U + n_act) * hist_cap;
                prev_fs[n_act] = can_sub ? (sym.obl_pool_prev.data() + j * prev_cap) : nullptr;
                active_map[n_act] = j;
                ++n_act;
            }
            if (n_act == 0U) {
                continue;
            }
            build_obl_pool_hist_group(n_act, cols, strides, hist_fs, prev_fs, leaf_rows, n_root,
                                      is_contiguous, leaf_ids, g_seq, h_seq, 0U, depth_limit,
                                      n_leaves, n_small, small_bit, sym, leaf_c, can_sub,
                                      sym.regq_active);
            for (std::size_t ai = 0; ai < n_act; ++ai) {
                const std::size_t j = active_map[ai];
                const auto& pc = sym.obl_pool_cands[j];
                double cg = -std::numeric_limits<double>::infinity();
                std::int64_t thr = 0;
                bool nl = true;
                bool found = false;
                scan_sym_oblique_hist(hist_fs[ai], n_leaves, leaf_g, leaf_h, leaf_c, parent_score,
                                      lam, min_h, min_c, min_gain, pc.pmin, pc.range, pc.has_nan,
                                      cg, thr, nl, found, nullptr, leaf_q,
                                      use_qe ? pc.qe : nullptr, pq, sym.regq_active);
                if (found) {
                    ObliqueSplitCandidate& cand = cands[j];
                    cand.gain = cg;
                    cand.k = pc.k;
                    for (std::uint8_t q = 0; q < pc.k; ++q) {
                        cand.features[q] = pc.features[q];
                        cand.num_indices[q] = pc.num_indices[q];
                        cand.weights[q] = pc.weights[q];
                        cand.fill[q] = pc.fill[q];
                    }
                    cand.threshold = thr;
                    cand.nan_go_left = nl;
                    cand.valid = true;
                    cand.n_cuts = pc.n_cuts;
                    cand.nan_fill = pc.nan_fill;
                    cand.fine = pc.fine;
                }
            }
        }
        for (std::size_t j = 0; j < m; ++j) {
            if (cands[j].valid && cands[j].gain > best.gain) {
                best = cands[j];
            }
        }
        return best;
    }

    if (sym.ucfg.mode > 0) {
        // MITER_EXP_UGAIN: every candidate through the exact int64 projection (the same bins and
        // thresholds as the fast paths), with a Q histogram next to each histogram.
#ifdef _OPENMP
        const int nt = ((n_threads > 1) && (m >= 2U) && (n_root * m >= 32768U)) ? n_threads : 1;
#endif
        // SymmetricWorkspace::ug_skip_q: no Q histograms (nobody reads them in this tree).
        const bool skip_q = sym.ug_skip_q;
        const float* g2 = skip_q ? nullptr : sym.ug_g2.data();
        const double g2_us = sym.ug_g2_us; // (g s)^2 -> g^2
        const double* leaf_q = sym.ug_leaf_q;
        const UgNoise pq_lv = ug_noise_of(sym);
        const UgNoise* pq = (pq_lv.phi != nullptr) ? &pq_lv : nullptr;
        std::vector<ObliqueSplitCandidate> cands(m);
        // MITER_EXP_BRD=obltop (brd-speed round 2): every candidate is ranked by a cheap screen
        // (hybrid edges of a 256-row sample, plain Newton gain); the exact path (hybrid edges, Q
        // histogram, UGAIN scorer) runs on the kOblTop best only. The level's candidate count m
        // (A1) is unchanged.
        constexpr std::size_t kOblTop = 3U;
        const bool top = sym.brd.obltop && m > kOblTop;
        std::vector<double> screen_gain(top ? m : 0U, -std::numeric_limits<double>::infinity());
        std::vector<double> ps_plain(top ? n_leaves : 0U, 0.0);
        for (std::size_t l = 0; top && l < n_leaves; ++l) {
            ps_plain[l] = (leaf_g[l] * leaf_g[l]) / (leaf_h[l] + lam);
        }
        const auto run_cand = [&](std::size_t j, bool screen) {
            const std::uint8_t k = scratch.cand_k[j];
            if (k < 2U) {
                return;
            }
            const std::uint32_t* fn = scratch.cand_num_idx.data() + j * kObliqueMaxK;
            const std::uint32_t* fg = scratch.cand_feat.data() + j * kObliqueMaxK;
            const std::int16_t* w = scratch.cand_w.data() + j * kObliqueMaxK;
#ifdef _OPENMP
            const auto tid = (nt > 1) ? static_cast<std::size_t>(omp_get_thread_num()) : 0U;
#else
            const std::size_t tid = 0U;
#endif
            // Pass 1: each row's projection (kMissing where a code is missing), min and max.
            constexpr std::int64_t kMissing = std::numeric_limits<std::int64_t>::min();
            // One slot per thread of the workspace's row positions (MITER_EXP_MC=shex: n_root is K
            // stacked copies of the rows, so a slot of n_rows would overlap the next thread's).
            std::int64_t* proj = sym.ug_proj.data() + tid * (sym.ug_proj.size() / sym.max_threads);
            std::int64_t pmin = std::numeric_limits<std::int64_t>::max();
            std::int64_t pmax = std::numeric_limits<std::int64_t>::min();
            std::int32_t vcnt = 0;
            const std::int16_t* col[kObliqueMaxK] = {};
            // MITER_EXP_BRD=oblnan0: a NaN input at its z = 0 code; missing only when all k are.
            const bool nanfill = sym.brd.oblnan0;
            std::int16_t fq[kObliqueMaxK] = {};
            for (std::uint8_t q = 0; q < k; ++q) {
                col[q] = codes + static_cast<std::size_t>(fn[q]) * n_rows;
                fq[q] = nanfill ? sym.obl_wh.nan_fill(fn[q]) : std::int16_t{0};
            }
            // MITER_EXP_BRD=oblfine: the projection on the 24-bit fine codes.
            const std::int32_t* fcol[3] = {};
            const bool fine_c = fine_ok_for(fn, k, fcol);
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::size_t idx = is_contiguous ? t : leaf_rows[t];
                std::int64_t acc = 0;
                bool miss = false;
                if (fine_c) {
                    const std::int32_t cs[3] = {fcol[0][idx], fcol[1][idx],
                                                (k == 3U) ? fcol[2][idx] : std::int32_t{0}};
                    miss = !oblique_fine_project(cs, w, fq, k, nanfill, acc);
                } else if (nanfill) {
                    std::uint8_t nn = 0U;
                    for (std::uint8_t q = 0; q < k; ++q) {
                        std::int16_t c = col[q][idx];
                        if (c == kQ16SignedNanCode) {
                            ++nn;
                            c = fq[q];
                        }
                        acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                    }
                    miss = nn == k;
                } else {
                    for (std::uint8_t q = 0; q < k; ++q) {
                        const std::int16_t c = col[q][idx];
                        miss = miss || (c == kQ16SignedNanCode);
                        acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                    }
                }
                if (miss) {
                    proj[t] = kMissing;
                } else {
                    proj[t] = acc;
                    pmin = std::min(pmin, acc);
                    pmax = std::max(pmax, acc);
                    ++vcnt;
                }
            }
            const std::int32_t c_nan_tot = static_cast<std::int32_t>(n_root) - vcnt;
            if (vcnt < 1 || (pmin >= pmax && c_nan_tot == 0)) {
                return;
            }
            const std::int64_t range = pmax - pmin + 1;
            FastDiv64 div;
            div.prepare(static_cast<std::uint64_t>(range));
            if (screen) {
                // MITER_EXP_BRD=obltop screen: the hybrid edges of a <= 256-row systematic sample
                // of the valid projections, g / h / c only, the plain Newton gain; only the ranking
                // of the candidates is used.
                std::int64_t* sv = sym.qb_buf.data() + 3U * tid * n_root;
                constexpr std::size_t kScreenSample = 256U;
                const auto nvalid = static_cast<std::size_t>(vcnt);
                const std::size_t sstride = (nvalid + kScreenSample - 1U) / kScreenSample;
                std::size_t ns = 0U;
                std::size_t iv = 0U;
                for (std::size_t t = 0; t < n_root; ++t) {
                    if (proj[t] != kMissing) {
                        if (iv % sstride == 0U) {
                            sv[ns++] = proj[t];
                        }
                        ++iv;
                    }
                }
                std::int64_t sqe[kObliqueBins] = {};
                exp_obl::obl_hybrid_edges_unsorted(sv, sv + n_root, ns, pmin, pmax, sqe,
                                                   kObliqueBins);
                HistBin* sh =
                    sym.oblique_thread_hists.data() + tid * sym.max_level_leaves * kStride;
                std::memset(static_cast<void*>(sh), 0, hist_elems * sizeof(HistBin));
                for (std::size_t t = 0; t < n_root; ++t) {
                    const std::int64_t pv = proj[t];
                    const std::uint8_t b =
                        (pv == kMissing) ? kMissingBinSentinel : oblique_qbin_index64(sqe, pv);
                    HistBin& dst = sh[static_cast<std::size_t>(leaf_ids[t]) * kStride + b];
                    dst.g += static_cast<double>(g_seq[t]);
                    dst.h += static_cast<double>(h_seq[t]);
                    dst.c += 1;
                }
                double sgain = -std::numeric_limits<double>::infinity();
                std::int64_t sthr = 0;
                bool snl = true;
                bool sfound = false;
                scan_sym_oblique_hist(sh, n_leaves, leaf_g, leaf_h, leaf_c, ps_plain.data(), lam,
                                      min_h, min_c, -std::numeric_limits<double>::infinity(), pmin,
                                      range, c_nan_tot > 0, sgain, sthr, snl, sfound);
                screen_gain[j] = sfound ? sgain : -std::numeric_limits<double>::infinity();
                return;
            }
            // MITER_EXP_OBL_QBINS: equal-count edges of the valid projections (qb_buf scratch);
            // MITER_EXP_BRD=obl: the hybrid 32 + 8 edges (exp_obl::obl_hybrid_edges).
            const bool use_qe = sym.obl_qbins || sym.brd.obl;
            std::int64_t qe[kObliqueBins] = {};
            std::uint32_t n_cuts = 0U; // MITER_EXP_BRD=obl (P-1)
            if (use_qe) {
                std::int64_t* vals = sym.qb_buf.data() + 3U * tid * n_root;
                std::size_t nv = 0U;
                if (sym.brd.obl && sym.brd.obledge && exp_fast::cfg().axisfast &&
                    static_cast<std::size_t>(vcnt) > exp_obl::kEdgeSample) {
                    const std::size_t sstride =
                        (static_cast<std::size_t>(vcnt) + exp_obl::kEdgeSample - 1U) /
                        exp_obl::kEdgeSample;
                    std::size_t iv = 0U;
                    for (std::size_t t = 0; t < n_root; ++t) {
                        const std::int64_t pv = proj[t];
                        if (pv != kMissing) {
                            if (iv % sstride == 0U) {
                                vals[nv++] = pv;
                            }
                            ++iv;
                        }
                    }
                } else {
                    for (std::size_t t = 0; t < n_root; ++t) {
                        if (proj[t] != kMissing) {
                            vals[nv++] = proj[t];
                        }
                    }
                }
                if (sym.brd.obl) {
                    // MITER_EXP_BRD=obledge: the edges from a row sample (all rows binned below).
                    const std::size_t ns =
                        (sym.brd.obledge && !(exp_fast::cfg().axisfast &&
                                              static_cast<std::size_t>(vcnt) >
                                                  exp_obl::kEdgeSample))
                            ? exp_obl::obl_edge_sample(vals, nv)
                            : nv;
                    n_cuts = static_cast<std::uint32_t>(exp_obl::obl_hybrid_edges_unsorted(
                        vals, vals + n_root, ns, pmin, pmax, qe, kObliqueBins));
                } else {
                    oblique_equal_count_edges_unsorted(vals, vals + n_root, nv, pmin, pmax,
                                                       pmax + 1, qe);
                    qe[kObliqueBins - 1] = pmax + 1;
                }
            }
            HistBin* hist = sym.oblique_thread_hists.data() + tid * sym.max_level_leaves * kStride;
            HistBin* qhist =
                skip_q ? nullptr : (sym.ug_qobl.data() + tid * sym.max_level_leaves * kStride);
            std::memset(static_cast<void*>(hist), 0, hist_elems * sizeof(HistBin));
            if (qhist != nullptr) {
                std::memset(static_cast<void*>(qhist), 0, hist_elems * sizeof(HistBin));
            }
            // Pass 2: bins (the fast paths' floor((p - pmin) * 64 / range)) and the four sums.
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::int64_t pv = proj[t];
                const std::uint8_t b = (pv == kMissing) ? kMissingBinSentinel
                                       : use_qe ? oblique_qbin_index64(qe, pv)
                                                : static_cast<std::uint8_t>(div.div(
                                                      static_cast<std::uint64_t>(pv - pmin) *
                                                      static_cast<std::uint64_t>(kObliqueBins)));
                const std::size_t cell = static_cast<std::size_t>(leaf_ids[t]) * kStride + b;
                hist[cell].g += static_cast<double>(g_seq[t]);
                hist[cell].h += static_cast<double>(h_seq[t]);
                hist[cell].c += 1;
                if (qhist != nullptr) {
                    qhist[cell].g += static_cast<double>(g2[t]) * g2_us;
                }
            }
            double cg = -std::numeric_limits<double>::infinity();
            std::int64_t thr = 0;
            bool nl = true;
            bool found = false;
            scan_sym_oblique_hist(hist, n_leaves, leaf_g, leaf_h, leaf_c, parent_score, lam, min_h,
                                  min_c, min_gain, pmin, range, c_nan_tot > 0, cg, thr, nl, found,
                                  qhist, leaf_q, use_qe ? qe : nullptr, pq);
            if (found) {
                ObliqueSplitCandidate& cand = cands[j];
                cand.gain = cg;
                cand.k = k;
                for (std::uint8_t q = 0; q < k; ++q) {
                    cand.features[q] = fg[q];
                    cand.num_indices[q] = fn[q];
                    cand.weights[q] = w[q];
                }
                cand.threshold = thr;
                cand.nan_go_left = nl;
                cand.valid = true;
                cand.n_cuts = n_cuts;
                cand.nan_fill = nanfill;
                cand.fine = fine_c;
                for (std::uint8_t q = 0; q < k; ++q) {
                    cand.fill[q] = fq[q];
                }
            }
        };
        std::vector<std::size_t> sel;
        if (top) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
#endif
            for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(m); ++js) {
                run_cand(static_cast<std::size_t>(js), true);
            }
            std::vector<std::size_t> order(m);
            for (std::size_t j = 0; j < m; ++j) {
                order[j] = j;
            }
            std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
                return screen_gain[x] > screen_gain[y];
            });
            for (std::size_t r = 0; r < kOblTop; ++r) {
                if (screen_gain[order[r]] > -std::numeric_limits<double>::infinity()) {
                    sel.push_back(order[r]);
                }
            }
            std::sort(sel.begin(), sel.end());
        } else {
            sel.resize(m);
            for (std::size_t j = 0; j < m; ++j) {
                sel[j] = j;
            }
        }
        const auto n_sel = static_cast<std::ptrdiff_t>(sel.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
#endif
        for (std::ptrdiff_t si = 0; si < n_sel; ++si) {
            run_cand(sel[static_cast<std::size_t>(si)], false);
        }
        for (std::size_t j = 0; j < m; ++j) {
            if (cands[j].valid && cands[j].gain > best.gain) {
                best = cands[j];
            }
        }
        return best;
    }

    if (sym.obl_qbins || sym.brd.obl) {
        // MITER_EXP_BRD=obl takes this path too, with the hybrid edges.
        // MITER_EXP_OBL_QBINS: each candidate's exact int64 projection, binned into kObliqueBins
        // equal-count bins over the level's valid rows and scanned with the edges as thresholds.
        // The edges are order statistics found by radix selection (oblique_equal_count_edges_
        // unsorted), the bin index is a branchless binary search (oblique_qbin_index64) and each
        // row is projected once (qb_buf): the same model as sorting and std::upper_bound.
#ifdef _OPENMP
        const int nt = ((n_threads > 1) && (m >= 2U) && (n_root * m >= 32768U)) ? n_threads : 1;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1)
#endif
        for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(m); ++js) {
            const auto j = static_cast<std::size_t>(js);
            ObliqueSplitCandidate cand;
            const std::uint8_t k = scratch.cand_k[j];
            if (k >= 2U) {
                const std::uint32_t* fn = scratch.cand_num_idx.data() + j * kObliqueMaxK;
                const std::uint32_t* fg = scratch.cand_feat.data() + j * kObliqueMaxK;
                const std::int16_t* w = scratch.cand_w.data() + j * kObliqueMaxK;
#ifdef _OPENMP
                const auto tid = (nt > 1) ? static_cast<std::size_t>(omp_get_thread_num()) : 0U;
#else
                const std::size_t tid = 0U;
#endif
                constexpr std::int64_t kMissing = std::numeric_limits<std::int64_t>::min();
                std::int64_t* proj = sym.qb_buf.data() + 3U * tid * n_root;
                std::int64_t* vals = proj + n_root;
                const std::int16_t* col[kObliqueMaxK] = {};
                // MITER_EXP_BRD=oblnan0: a NaN input at its z = 0 code; missing when all k are.
                const bool nanfill = sym.brd.oblnan0;
                std::int16_t fq[kObliqueMaxK] = {};
                for (std::uint8_t q = 0; q < k; ++q) {
                    col[q] = codes + static_cast<std::size_t>(fn[q]) * n_rows;
                    fq[q] = nanfill ? sym.obl_wh.nan_fill(fn[q]) : std::int16_t{0};
                }
                // MITER_EXP_BRD=oblfine: the projection on the 24-bit fine codes.
                const std::int32_t* fcol[3] = {};
                const bool fine_c = fine_ok_for(fn, k, fcol);
                std::int64_t pmin = std::numeric_limits<std::int64_t>::max();
                std::int64_t pmax = std::numeric_limits<std::int64_t>::min();
                std::size_t vcnt = 0U;
                for (std::size_t t = 0; t < n_root; ++t) {
                    const std::size_t idx = is_contiguous ? t : leaf_rows[t];
                    std::int64_t acc = 0;
                    bool miss = false;
                    if (fine_c) {
                        const std::int32_t cs[3] = {fcol[0][idx], fcol[1][idx],
                                                    (k == 3U) ? fcol[2][idx] : std::int32_t{0}};
                        miss = !oblique_fine_project(cs, w, fq, k, nanfill, acc);
                    } else if (nanfill) {
                        std::uint8_t nn = 0U;
                        for (std::uint8_t q = 0; q < k; ++q) {
                            std::int16_t c = col[q][idx];
                            if (c == kQ16SignedNanCode) {
                                ++nn;
                                c = fq[q];
                            }
                            acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                        }
                        miss = nn == k;
                    } else {
                        for (std::uint8_t q = 0; q < k; ++q) {
                            const std::int16_t c = col[q][idx];
                            miss = miss || (c == kQ16SignedNanCode);
                            acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                        }
                    }
                    if (miss) {
                        proj[t] = kMissing;
                    } else {
                        proj[t] = acc;
                        vals[vcnt++] = acc;
                        pmin = std::min(pmin, acc);
                        pmax = std::max(pmax, acc);
                    }
                }
                const auto c_nan_tot = static_cast<std::int32_t>(n_root - vcnt);
                if (vcnt >= 1U && (pmin < pmax || c_nan_tot > 0)) {
                    std::int64_t qe[kObliqueBins] = {};
                    std::uint32_t n_cuts = 0U; // MITER_EXP_BRD=obl (P-1)
                    if (sym.brd.obl) {
                        // MITER_EXP_BRD=obledge: the edges from a row sample.
                        const std::size_t ns =
                            sym.brd.obledge ? exp_obl::obl_edge_sample(vals, vcnt) : vcnt;
                        n_cuts = static_cast<std::uint32_t>(exp_obl::obl_hybrid_edges_unsorted(
                            vals, vals + n_root, ns, pmin, pmax, qe, kObliqueBins));
                    } else {
                        oblique_equal_count_edges_unsorted(vals, vals + n_root, vcnt, pmin, pmax,
                                                           pmax + 1, qe);
                        qe[kObliqueBins - 1] = pmax + 1;
                    }
                    HistBin* hist =
                        sym.oblique_thread_hists.data() + tid * sym.max_level_leaves * kStride;
                    std::memset(static_cast<void*>(hist), 0, hist_elems * sizeof(HistBin));
                    for (std::size_t t = 0; t < n_root; ++t) {
                        const std::int64_t pv = proj[t];
                        const std::uint8_t b =
                            (pv == kMissing) ? kMissingBinSentinel : oblique_qbin_index64(qe, pv);
                        HistBin& dst = hist[static_cast<std::size_t>(leaf_ids[t]) * kStride + b];
                        dst.g += static_cast<double>(g_seq[t]);
                        dst.h += static_cast<double>(h_seq[t]);
                        dst.c += 1;
                    }
                    double cg = -std::numeric_limits<double>::infinity();
                    std::int64_t thr = 0;
                    bool nl = true;
                    bool found = false;
                    scan_sym_oblique_hist(hist, n_leaves, leaf_g, leaf_h, leaf_c, parent_score, lam,
                                          min_h, min_c, min_gain, pmin, pmax - pmin + 1,
                                          c_nan_tot > 0, cg, thr, nl, found, nullptr, nullptr, qe);
                    if (found) {
                        cand.gain = cg;
                        cand.k = k;
                        for (std::uint8_t q = 0; q < k; ++q) {
                            cand.features[q] = fg[q];
                            cand.num_indices[q] = fn[q];
                            cand.weights[q] = w[q];
                        }
                        cand.threshold = thr;
                        cand.nan_go_left = nl;
                        cand.valid = true;
                        cand.n_cuts = n_cuts;
                        cand.nan_fill = nanfill;
                        cand.fine = fine_c;
                        for (std::uint8_t q = 0; q < k; ++q) {
                            cand.fill[q] = fq[q];
                        }
                    }
                }
            }
            scratch.i64_candidates[j] = cand;
        }
        for (std::size_t j = 0; j < m; ++j) {
            const ObliqueSplitCandidate& c = scratch.i64_candidates[j];
            if (c.valid && c.gain > best.gain) {
                best = c;
            }
        }
        return best;
    }

    if (!all_k_le3) {
        // Fallback exact int64 projection path for k_proj > 3.
        const bool use_omp = (n_threads > 1) && (m >= 2U) && (n_root * m >= 32768U);
        if (use_omp) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
            for (std::ptrdiff_t js = 0; js < static_cast<std::ptrdiff_t>(m); ++js) {
                const auto j = static_cast<std::size_t>(js);
                ObliqueSplitCandidate cand;
                const std::uint8_t k = scratch.cand_k[j];
                if (k >= 2U) {
                    const std::uint32_t* fn = scratch.cand_num_idx.data() + j * kObliqueMaxK;
                    const std::uint32_t* fg = scratch.cand_feat.data() + j * kObliqueMaxK;
                    const std::int16_t* w = scratch.cand_w.data() + j * kObliqueMaxK;
                    std::int64_t pmin = std::numeric_limits<std::int64_t>::max();
                    std::int64_t pmax = std::numeric_limits<std::int64_t>::min();
                    std::int32_t vcnt = 0;
                    for (std::size_t t = 0; t < n_root; ++t) {
                        const std::size_t idx = is_contiguous ? t : leaf_rows[t];
                        bool miss = false;
                        std::int64_t acc = 0;
                        for (std::uint8_t q = 0; q < k; ++q) {
                            const std::int16_t c =
                                codes[static_cast<std::size_t>(fn[q]) * n_rows + idx];
                            if (c == kQ16SignedNanCode) {
                                miss = true;
                                break;
                            }
                            acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                        }
                        if (!miss) {
                            pmin = std::min(pmin, acc);
                            pmax = std::max(pmax, acc);
                            ++vcnt;
                        }
                    }
                    const std::int32_t c_nan_tot = static_cast<std::int32_t>(n_root) - vcnt;
                    if (vcnt >= 1 && (pmin < pmax || c_nan_tot > 0)) {
                        const std::int64_t range = pmax - pmin + 1;
                        FastDiv64 div;
                        div.prepare(static_cast<std::uint64_t>(range));
#ifdef _OPENMP
                        const auto tid = static_cast<std::size_t>(omp_get_thread_num());
#else
                        const std::size_t tid = 0U;
#endif
                        HistBin* hist =
                            sym.oblique_thread_hists.data() + tid * sym.max_level_leaves * kStride;
                        std::memset(static_cast<void*>(hist), 0, hist_elems * sizeof(HistBin));
                        for (std::size_t t = 0; t < n_root; ++t) {
                            const std::size_t idx = is_contiguous ? t : leaf_rows[t];
                            bool miss = false;
                            std::int64_t acc = 0;
                            for (std::uint8_t q = 0; q < k; ++q) {
                                const std::int16_t c =
                                    codes[static_cast<std::size_t>(fn[q]) * n_rows + idx];
                                if (c == kQ16SignedNanCode) {
                                    miss = true;
                                    break;
                                }
                                acc +=
                                    static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                            }
                            const std::uint8_t b =
                                miss ? kMissingBinSentinel
                                     : static_cast<std::uint8_t>(
                                           div.div(static_cast<std::uint64_t>(acc - pmin) *
                                                   static_cast<std::uint64_t>(kObliqueBins)));
                            HistBin& dst =
                                hist[static_cast<std::size_t>(leaf_ids[t]) * kStride + b];
                            dst.g += static_cast<double>(g_seq[t]);
                            dst.h += static_cast<double>(h_seq[t]);
                            dst.c += 1;
                        }
                        double cg = -std::numeric_limits<double>::infinity();
                        std::int64_t thr = 0;
                        bool nl = true;
                        bool found = false;
                        scan_sym_oblique_hist(hist, n_leaves, leaf_g, leaf_h, leaf_c, parent_score,
                                              lam, min_h, min_c, min_gain, pmin, range,
                                              c_nan_tot > 0, cg, thr, nl, found);
                        if (found) {
                            cand.gain = cg;
                            cand.k = k;
                            for (std::uint8_t q = 0; q < k; ++q) {
                                cand.features[q] = fg[q];
                                cand.num_indices[q] = fn[q];
                                cand.weights[q] = w[q];
                            }
                            cand.threshold = thr;
                            cand.nan_go_left = nl;
                            cand.valid = true;
                        }
                    }
                }
                scratch.i64_candidates[j] = cand;
            }
            for (std::size_t j = 0; j < m; ++j) {
                const ObliqueSplitCandidate& c = scratch.i64_candidates[j];
                if (c.valid && c.gain > best.gain) {
                    best = c;
                }
            }
            return best;
        }

        HistBin* hist = sym.oblique_thread_hists.data();
        for (std::size_t j = 0; j < m; ++j) {
            const std::uint8_t k = scratch.cand_k[j];
            if (k < 2U) {
                continue;
            }
            const std::uint32_t* fn = scratch.cand_num_idx.data() + j * kObliqueMaxK;
            const std::uint32_t* fg = scratch.cand_feat.data() + j * kObliqueMaxK;
            const std::int16_t* w = scratch.cand_w.data() + j * kObliqueMaxK;
            std::int64_t pmin = std::numeric_limits<std::int64_t>::max();
            std::int64_t pmax = std::numeric_limits<std::int64_t>::min();
            std::int32_t vcnt = 0;
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::size_t idx = is_contiguous ? t : leaf_rows[t];
                bool miss = false;
                std::int64_t acc = 0;
                for (std::uint8_t q = 0; q < k; ++q) {
                    const std::int16_t c = codes[static_cast<std::size_t>(fn[q]) * n_rows + idx];
                    if (c == kQ16SignedNanCode) {
                        miss = true;
                        break;
                    }
                    acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                }
                if (!miss) {
                    pmin = std::min(pmin, acc);
                    pmax = std::max(pmax, acc);
                    ++vcnt;
                }
            }
            const std::int32_t c_nan_tot = static_cast<std::int32_t>(n_root) - vcnt;
            if (vcnt < 1 || (pmin >= pmax && c_nan_tot == 0)) {
                continue;
            }
            const std::int64_t range = pmax - pmin + 1;
            FastDiv64 div;
            div.prepare(static_cast<std::uint64_t>(range));
            std::memset(static_cast<void*>(hist), 0, hist_elems * sizeof(HistBin));
            for (std::size_t t = 0; t < n_root; ++t) {
                const std::size_t idx = is_contiguous ? t : leaf_rows[t];
                bool miss = false;
                std::int64_t acc = 0;
                for (std::uint8_t q = 0; q < k; ++q) {
                    const std::int16_t c = codes[static_cast<std::size_t>(fn[q]) * n_rows + idx];
                    if (c == kQ16SignedNanCode) {
                        miss = true;
                        break;
                    }
                    acc += static_cast<std::int64_t>(w[q]) * static_cast<std::int64_t>(c);
                }
                const std::uint8_t b = miss ? kMissingBinSentinel
                                            : static_cast<std::uint8_t>(div.div(
                                                  static_cast<std::uint64_t>(acc - pmin) *
                                                  static_cast<std::uint64_t>(kObliqueBins)));
                HistBin& dst = hist[static_cast<std::size_t>(leaf_ids[t]) * kStride + b];
                dst.g += static_cast<double>(g_seq[t]);
                dst.h += static_cast<double>(h_seq[t]);
                dst.c += 1;
            }
            double cg = best.gain;
            std::int64_t thr = 0;
            bool nl = true;
            bool found = false;
            scan_sym_oblique_hist(hist, n_leaves, leaf_g, leaf_h, leaf_c, parent_score, lam, min_h,
                                  min_c, min_gain, pmin, range, c_nan_tot > 0, cg, thr, nl, found);
            if (found) {
                best.gain = cg;
                best.k = k;
                for (std::uint8_t q = 0; q < k; ++q) {
                    best.features[q] = fg[q];
                    best.num_indices[q] = fn[q];
                    best.weights[q] = w[q];
                }
                best.threshold = thr;
                best.nan_go_left = nl;
                best.valid = true;
            }
        }
        return best;
    }

    const bool store_proj = (n_root * m <= scratch.proj_buf.size());
    // MITER_EXP_QHIST integer kernels: only on the tree's own rows (not the oblique_sample_rows
    // sample, whose gradients are a gathered copy).
    // (the tree's rows, or the oblique_sample_rows sample with its gathered packed words).
    const std::uint64_t* qw_seq = nullptr;
    if (sym.q_int) {
        if (g_seq == sym.q_g.data()) {
            qw_seq = sym.q_w.data();
        } else if (g_seq == sym.samp_g.data() && sym.samp_qw.size() >= n_root) {
            qw_seq = sym.samp_qw.data();
        }
    }
    const bool qmode = qw_seq != nullptr;
    std::int32_t* proj_buf = scratch.proj_buf.data();
    const std::size_t n_chunks = (n_root + kDetChunkRows - 1U) / kDetChunkRows;
    const ObliqueCandMeta* metas = scratch.cand_meta.data();
    const std::uint32_t* used_feats = scratch.used_num_feats.data();

    // Pass 1: chunked bounds calculation (and optional proj_buf write).
    if (n_threads > 1 && n_chunks > 1U && n_root * m >= 32768U) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t c = 0; c < static_cast<std::ptrdiff_t>(n_chunks); ++c) {
            const auto cu = static_cast<std::size_t>(c);
            const std::size_t r0 = cu * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
#ifdef _OPENMP
            const auto tid = static_cast<std::size_t>(omp_get_thread_num());
#else
            const std::size_t tid = 0U;
#endif
            std::int16_t* feat_tile =
                scratch.thread_feat_buf.data() + tid * scratch.max_used_feats * kObliqueMicroBlock;
            const std::int16_t** col_ptrs =
                scratch.thread_col_ptrs.data() + tid * scratch.max_used_feats;
            sym_oblique_pass1_chunk(codes, n_rows, leaf_rows, n_root, is_contiguous, r0, r1, m,
                                    metas, n_used, used_feats, any_has_nan, store_proj, proj_buf,
                                    feat_tile, col_ptrs, scratch.chunk_pmin.data() + cu * m,
                                    scratch.chunk_pmax.data() + cu * m,
                                    scratch.chunk_valid_cnt.data() + cu * m);
        }
    } else {
        std::int16_t* feat_tile = scratch.thread_feat_buf.data();
        const std::int16_t** col_ptrs = scratch.thread_col_ptrs.data();
        for (std::size_t c = 0; c < n_chunks; ++c) {
            const std::size_t r0 = c * kDetChunkRows;
            const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
            sym_oblique_pass1_chunk(codes, n_rows, leaf_rows, n_root, is_contiguous, r0, r1, m,
                                    metas, n_used, used_feats, any_has_nan, store_proj, proj_buf,
                                    feat_tile, col_ptrs, scratch.chunk_pmin.data() + c * m,
                                    scratch.chunk_pmax.data() + c * m,
                                    scratch.chunk_valid_cnt.data() + c * m);
        }
    }

    std::size_t n_active = 0U;
    for (std::size_t j = 0; j < m; ++j) {
        std::int32_t pmin = std::numeric_limits<std::int32_t>::max();
        std::int32_t pmax = std::numeric_limits<std::int32_t>::min();
        std::int32_t vcnt = 0;
        for (std::size_t c = 0; c < n_chunks; ++c) {
            const std::size_t idx = c * m + j;
            pmin = std::min(pmin, scratch.chunk_pmin[idx]);
            pmax = std::max(pmax, scratch.chunk_pmax[idx]);
            vcnt += scratch.chunk_valid_cnt[idx];
        }
        scratch.cand_pmin[j] = pmin;
        scratch.cand_pmax[j] = pmax;
        scratch.cand_valid_cnt[j] = vcnt;
        const bool has_miss = vcnt < static_cast<std::int32_t>(n_root);
        if (scratch.cand_k[j] >= 2U && vcnt >= 1 && (pmin < pmax || (pmin == pmax && has_miss))) {
            const std::int64_t range =
                static_cast<std::int64_t>(pmax) - static_cast<std::int64_t>(pmin) + 1;
            scratch.active_cands[n_active] = static_cast<std::uint32_t>(j);
            scratch.active_ranges[n_active] = range;
            scratch.active_divs[n_active].prepare(static_cast<std::uint64_t>(range));
            ++n_active;
        }
    }
    if (n_active == 0U) {
        return best;
    }

    // Pass 2 + scan: candidate-parallel when >= 2 active candidates, else deterministic chunk-wave.
    if (n_threads > 1 && n_active >= 2U && n_root * n_active >= 32768U) {
        // Each task fills a group of up to 4 candidates' histograms in one sweep (see
        // sym_oblique_pass2_multi); smaller groups when there are too few candidates to keep every
        // thread busy. Each candidate's result lands in its own slot, so grouping changes nothing.
        const auto nt = static_cast<std::size_t>(n_threads);
        const std::size_t grp = hist_group_size(n_active, nt);
        const std::size_t n_groups = (n_active + grp - 1U) / grp;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
        for (std::ptrdiff_t gs = 0; gs < static_cast<std::ptrdiff_t>(n_groups); ++gs) {
#ifdef _OPENMP
            const auto tid = static_cast<std::size_t>(omp_get_thread_num());
#else
            const std::size_t tid = 0U;
#endif
            const std::size_t a0 = static_cast<std::size_t>(gs) * grp;
            const std::size_t gl = std::min(grp, n_active - a0);
            const ObliqueCandMeta* g_cms[4];
            std::int32_t g_pmins[4];
            FastDiv64 g_divs[4];
            const std::int32_t* g_pcols[4];
            HistBin* g_hists[4];
            for (std::size_t gi = 0; gi < gl; ++gi) {
                const std::uint32_t jj = scratch.active_cands[a0 + gi];
                g_cms[gi] = &metas[jj];
                g_pmins[gi] = scratch.cand_pmin[jj];
                g_divs[gi] = scratch.active_divs[a0 + gi];
                g_pcols[gi] = store_proj ? (proj_buf + jj * n_root) : nullptr;
                g_hists[gi] = sym.multi_hists.data() + (tid * 4U + gi) * hist_elems;
                if (!qmode) {
                    zero_active_leaves(g_hists[gi], n_leaves, kStride, leaf_c);
                }
            }
            if (qmode) {
                QBin* q_hists[4];
                for (std::size_t gi = 0; gi < gl; ++gi) {
                    q_hists[gi] = sym.q_obl.data() + (tid * 4U + gi) * hist_elems;
                }
                qsym_oblique_pass2_group(gl, codes, n_rows, leaf_rows, n_root, is_contiguous, g_cms,
                                         g_pmins, g_divs, store_proj, g_pcols, leaf_ids, sym,
                                         qw_seq, n_leaves, leaf_c, q_hists, g_hists);
            } else {
                sym_oblique_pass2_multi_n(
                    gl, sym.unit_h, codes, n_rows, leaf_rows, n_root, is_contiguous, g_cms, g_pmins,
                    g_divs, store_proj, g_pcols, leaf_ids, g_seq, h_seq, g_hists, n_leaves, leaf_c);
            }
            for (std::size_t gi = 0; gi < gl; ++gi) {
                const std::size_t a = a0 + gi;
                const std::uint32_t j = scratch.active_cands[a];
                const ObliqueCandMeta& cm = metas[j];
                const bool check_nan = (cm.has_nan != 0U) && (scratch.cand_valid_cnt[j] <
                                                              static_cast<std::int32_t>(n_root));
                const HistBin* hist = g_hists[gi];

                ObliqueSplitCandidate cand;
                double cg = -std::numeric_limits<double>::infinity();
                std::int64_t thr = 0;
                bool nl = true;
                bool found = false;
                scan_sym_oblique_hist(hist, n_leaves, leaf_g, leaf_h, leaf_c, parent_score, lam,
                                      min_h, min_c, min_gain,
                                      static_cast<std::int64_t>(scratch.cand_pmin[j]),
                                      scratch.active_ranges[a], check_nan, cg, thr, nl, found);
                if (found) {
                    cand.gain = cg;
                    cand.k = cm.k;
                    const std::uint32_t* fg = scratch.cand_feat.data() + j * kObliqueMaxK;
                    const std::uint32_t* fn = scratch.cand_num_idx.data() + j * kObliqueMaxK;
                    const std::int16_t* w = scratch.cand_w.data() + j * kObliqueMaxK;
                    for (std::uint8_t q = 0; q < cm.k; ++q) {
                        cand.features[q] = fg[q];
                        cand.num_indices[q] = fn[q];
                        cand.weights[q] = w[q];
                    }
                    cand.threshold = thr;
                    cand.nan_go_left = nl;
                    cand.valid = true;
                }
                scratch.i64_candidates[a] = cand;
            }
        }
        for (std::size_t a = 0; a < n_active; ++a) {
            const ObliqueSplitCandidate& cand = scratch.i64_candidates[a];
            if (cand.valid && cand.gain > best.gain) {
                best = cand;
            }
        }
        return best;
    }

    HistBin* hist = nullptr;
    const bool use_chunk_wave = (n_active == 1U) && (n_chunks > 1U) && (n_root >= 32768U);
    // Single-threaded, several candidates: fill their histograms kPass2Group at a time in one
    // sweep, then scan them in candidate order exactly as below.
    constexpr std::size_t kPass2Group = 4U;
    std::size_t grouped = 0U;
    if (!use_chunk_wave && n_active >= kPass2Group) {
        grouped = n_active - n_active % kPass2Group;
    }
    for (std::size_t a = 0; a < n_active; ++a) {
        const std::uint32_t j = scratch.active_cands[a];
        const ObliqueCandMeta& cm = metas[j];
        const bool check_nan =
            (cm.has_nan != 0U) && (scratch.cand_valid_cnt[j] < static_cast<std::int32_t>(n_root));
        const std::int32_t* p_col = store_proj ? (proj_buf + j * n_root) : nullptr;
        if (a < grouped) {
            const std::size_t slot = a % kPass2Group;
            if (slot == 0U) {
                const ObliqueCandMeta* g_cms[kPass2Group];
                std::int32_t g_pmins[kPass2Group];
                FastDiv64 g_divs[kPass2Group];
                const std::int32_t* g_pcols[kPass2Group];
                HistBin* g_hists[kPass2Group];
                for (std::size_t gi = 0; gi < kPass2Group; ++gi) {
                    const std::uint32_t jj = scratch.active_cands[a + gi];
                    g_cms[gi] = &metas[jj];
                    g_pmins[gi] = scratch.cand_pmin[jj];
                    g_divs[gi] = scratch.active_divs[a + gi];
                    g_pcols[gi] = store_proj ? (proj_buf + jj * n_root) : nullptr;
                    g_hists[gi] = sym.multi_hists.data() + gi * hist_elems;
                    if (!qmode) {
                        zero_active_leaves(g_hists[gi], n_leaves, kStride, leaf_c);
                    }
                }
                if (qmode) {
                    QBin* q_hists[kPass2Group];
                    for (std::size_t gi = 0; gi < kPass2Group; ++gi) {
                        q_hists[gi] = sym.q_obl.data() + gi * hist_elems;
                    }
                    qsym_oblique_pass2_group(kPass2Group, codes, n_rows, leaf_rows, n_root,
                                             is_contiguous, g_cms, g_pmins, g_divs, store_proj,
                                             g_pcols, leaf_ids, sym, qw_seq, n_leaves, leaf_c,
                                             q_hists, g_hists);
                } else {
                    sym_oblique_pass2_multi_n(kPass2Group, sym.unit_h, codes, n_rows, leaf_rows,
                                              n_root, is_contiguous, g_cms, g_pmins, g_divs,
                                              store_proj, g_pcols, leaf_ids, g_seq, h_seq, g_hists,
                                              n_leaves, leaf_c);
                }
            }
            hist = sym.multi_hists.data() + slot * hist_elems;
        } else {
            hist = sym.oblique_thread_hists.data();
            if (!(qmode && !use_chunk_wave)) {
                zero_active_leaves(hist, n_leaves, kStride, leaf_c);
            }
        }

        if (a < grouped) {
            // filled above
        } else if (qmode && !use_chunk_wave) {
            const ObliqueCandMeta* q_cms[1] = {&cm};
            const std::int32_t q_pmins[1] = {scratch.cand_pmin[j]};
            const FastDiv64 q_divs[1] = {scratch.active_divs[a]};
            const std::int32_t* q_pcols[1] = {p_col};
            QBin* q_hists[1] = {sym.q_obl1.data()};
            HistBin* h_out[1] = {hist};
            qsym_oblique_pass2_group(1U, codes, n_rows, leaf_rows, n_root, is_contiguous, q_cms,
                                     q_pmins, q_divs, store_proj, q_pcols, leaf_ids, sym, qw_seq,
                                     n_leaves, leaf_c, q_hists, h_out);
        } else if (!use_chunk_wave) {
            sym_oblique_pass2_cand(codes, n_rows, leaf_rows, n_root, is_contiguous, 0U, n_root, cm,
                                   scratch.cand_pmin[j], scratch.active_divs[a], store_proj, p_col,
                                   leaf_ids, g_seq, h_seq, hist);
        } else {
            for (std::size_t w_base = 0; w_base < n_chunks; w_base += kWaveChunks) {
                const std::size_t w_len = std::min(kWaveChunks, n_chunks - w_base);
                if (n_threads > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
                    for (std::ptrdiff_t w = 0; w < static_cast<std::ptrdiff_t>(w_len); ++w) {
                        const auto wu = static_cast<std::size_t>(w);
                        const std::size_t c = w_base + wu;
                        const std::size_t r0 = c * kDetChunkRows;
                        const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                        HistBin* wh = sym.wave_hists.data() + wu * hist_elems;
                        std::memset(static_cast<void*>(wh), 0, hist_elems * sizeof(HistBin));
                        sym_oblique_pass2_cand(codes, n_rows, leaf_rows, n_root, is_contiguous, r0,
                                               r1, cm, scratch.cand_pmin[j], scratch.active_divs[a],
                                               store_proj, p_col, leaf_ids, g_seq, h_seq, wh);
                    }
                } else {
                    for (std::size_t wu = 0; wu < w_len; ++wu) {
                        const std::size_t c = w_base + wu;
                        const std::size_t r0 = c * kDetChunkRows;
                        const std::size_t r1 = std::min(r0 + kDetChunkRows, n_root);
                        HistBin* wh = sym.wave_hists.data() + wu * hist_elems;
                        std::memset(static_cast<void*>(wh), 0, hist_elems * sizeof(HistBin));
                        sym_oblique_pass2_cand(codes, n_rows, leaf_rows, n_root, is_contiguous, r0,
                                               r1, cm, scratch.cand_pmin[j], scratch.active_divs[a],
                                               store_proj, p_col, leaf_ids, g_seq, h_seq, wh);
                    }
                }
                for (std::size_t w = 0; w < w_len; ++w) {
                    const HistBin* wh = sym.wave_hists.data() + w * hist_elems;
                    for (std::size_t b = 0; b < hist_elems; ++b) {
                        hist[b].g += wh[b].g;
                        hist[b].h += wh[b].h;
                        hist[b].c += wh[b].c;
                    }
                }
            }
        }

        double cg = best.gain;
        std::int64_t thr = 0;
        bool nl = true;
        bool found = false;
        scan_sym_oblique_hist(hist, n_leaves, leaf_g, leaf_h, leaf_c, parent_score, lam, min_h,
                              min_c, min_gain, static_cast<std::int64_t>(scratch.cand_pmin[j]),
                              scratch.active_ranges[a], check_nan, cg, thr, nl, found);
        if (found) {
            best.gain = cg;
            best.k = cm.k;
            const std::uint32_t* fg = scratch.cand_feat.data() + j * kObliqueMaxK;
            const std::uint32_t* fn = scratch.cand_num_idx.data() + j * kObliqueMaxK;
            const std::int16_t* w = scratch.cand_w.data() + j * kObliqueMaxK;
            for (std::uint8_t q = 0; q < cm.k; ++q) {
                best.features[q] = fg[q];
                best.num_indices[q] = fn[q];
                best.weights[q] = w[q];
            }
            best.threshold = thr;
            best.nan_go_left = nl;
            best.valid = true;
        }
    }
    return best;
}

// oblique_sample_rows: choose the oblique direction on a strided sample of the level's rows, then
// rebuild that direction's 64-bin histogram on all rows and scan it exactly as the full search
// would. Sequential sums in row order keep the result independent of the thread count.
ObliqueSplitCandidate find_sym_oblique_split_sampled(
    const Dataset& ds, const std::uint32_t* rows, std::size_t n_root, bool is_contiguous,
    const LeafId* leaf_ids, std::size_t n_leaves, const float* g_seq, const float* h_seq,
    const double* leaf_g, const double* leaf_h, const std::int32_t* leaf_c,
    const double* parent_score, std::size_t tree_index, int level, const Params& params,
    ObliqueScratch& scratch, SymmetricWorkspace& sym) {
    const auto target = static_cast<std::size_t>(params.oblique_sample_rows);
    const std::size_t stride = (n_root + target - 1U) / target;
    const std::size_t n_s = (n_root + stride - 1U) / stride;
    sym.samp_rows.resize(n_s);
    sym.samp_g.resize(n_s);
    sym.samp_h.resize(n_s);
    sym.samp_leaf.resize(n_s);
    if (sym.q_int) {
        sym.samp_qw.resize(n_s);
    }
    LeafBuf<double> sg(leaf_buf_n(n_leaves));
    LeafBuf<double> sh(leaf_buf_n(n_leaves));
    LeafBuf<std::int32_t> sc(leaf_buf_n(n_leaves));
    LeafBuf<double> sps(leaf_buf_n(n_leaves));
    for (std::size_t t = 0; t < n_s; ++t) {
        const std::size_t i = sample_row_index(t, stride, n_root);
        sym.samp_rows[t] = is_contiguous ? static_cast<std::uint32_t>(i) : rows[i];
        sym.samp_g[t] = g_seq[i];
        sym.samp_h[t] = h_seq[i];
        sym.samp_leaf[t] = leaf_ids[i];
        if (sym.q_int) {
            sym.samp_qw[t] = sym.q_w[i];
        }
        sg[leaf_ids[i]] += static_cast<double>(g_seq[i]);
        sh[leaf_ids[i]] += static_cast<double>(h_seq[i]);
        sc[leaf_ids[i]] += 1;
    }
    Params ps = params;
    const double frac = static_cast<double>(n_s) / static_cast<double>(n_root);
    ps.min_data_in_leaf = std::max(1, static_cast<int>(std::floor(params.min_data_in_leaf * frac)));
    ps.min_sum_hessian_in_leaf = params.min_sum_hessian_in_leaf * frac;
    ps.min_gain_to_split = 0.0;
    // The sample's gradient and hessian sums are about frac times the node's: L2 is scaled too, as
    // min_data_in_leaf and min_sum_hessian_in_leaf are (E19b).
    ps.lambda_l2 = params.lambda_l2 * frac;
    for (std::size_t l = 0; l < n_leaves; ++l) {
        sps[l] = (sg[l] * sg[l]) / (sh[l] + ps.lambda_l2);
    }
    // Without bagging the sampled rows are the same for every tree and level of this fit, so their
    // codes are gathered once into a contiguous matrix (bounded at 64M codes) and searched in
    // place.
    const std::size_t n_all = ds.n_rows();
    const std::size_t n_num = (n_all > 0U) ? ds.codes_col_major().size() / n_all : 0U;
    constexpr std::size_t kMaxSampCodes = std::size_t{1} << 26U;
    const bool materialize = is_contiguous && n_root == n_all && n_num * n_s <= kMaxSampCodes;
    if (materialize && sym.samp_codes_stride != stride) {
        const std::int16_t* src = ds.codes_col_major().data();
        sym.samp_codes.resize(n_num * n_s);
        for (std::size_t f = 0; f < n_num; ++f) {
            const std::int16_t* col = src + f * n_all;
            std::int16_t* dst = sym.samp_codes.data() + f * n_s;
            for (std::size_t t = 0; t < n_s; ++t) {
                dst[t] = col[sample_row_index(t, stride, n_all)];
            }
        }
        sym.samp_codes_stride = stride;
    }
    const ObliqueSplitCandidate pick =
        materialize
            ? find_sym_oblique_split(ds, sym.samp_rows.data(), n_s, true, sym.samp_leaf.data(),
                                     n_leaves, sym.samp_g.data(), sym.samp_h.data(), sg, sh, sc,
                                     sps, tree_index, level, ps, scratch, sym,
                                     sym.samp_codes.data(), n_s)
            : find_sym_oblique_split(ds, sym.samp_rows.data(), n_s, false, sym.samp_leaf.data(),
                                     n_leaves, sym.samp_g.data(), sym.samp_h.data(), sg, sh, sc,
                                     sps, tree_index, level, ps, scratch, sym);
    ObliqueSplitCandidate best;
    if (!pick.valid) {
        return best;
    }

    // Exact pass for the chosen direction on all rows, over fixed row chunks: per-chunk
    // projections, ranges and histograms in parallel, reduced in chunk order, so the sums do not
    // depend on the number of threads.
    const std::size_t n_rows = ds.n_rows();
    const std::int16_t* codes = ds.codes_col_major().data();
    const int k = pick.k;
    constexpr std::int64_t kNanProj = std::numeric_limits<std::int64_t>::min();
    constexpr std::size_t kRefitChunk = 32768U;
    const std::size_t n_chunks = (n_root + kRefitChunk - 1U) / kRefitChunk;
    [[maybe_unused]] const int n_threads = std::max(resolve_num_threads(params.n_jobs), 1);
    // narrow: k <= 3 on contiguous rows, where |p| <= 3 * 2^14 * 32767 < 2^31 - 1, so projections
    // are exact in int32 (INT32_MIN marks a missing row) and the loops vectorize.
    const bool narrow = is_contiguous && k <= 3;
    constexpr std::int32_t kNanProj32 = std::numeric_limits<std::int32_t>::min();
    if (narrow) {
        sym.samp_proj32.resize(n_root);
    } else {
        sym.samp_proj.resize(n_root);
    }
    sym.samp_chunk_min.assign(n_chunks, std::numeric_limits<std::int64_t>::max());
    sym.samp_chunk_max.assign(n_chunks, kNanProj);
    std::int64_t* projv = narrow ? nullptr : sym.samp_proj.data();
    std::int32_t* projv32 = narrow ? sym.samp_proj32.data() : nullptr;
    std::int64_t* cmin = sym.samp_chunk_min.data();
    std::int64_t* cmax = sym.samp_chunk_max.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (n_threads > 1 && n_chunks > 1U)
#endif
    for (std::ptrdiff_t ci = 0; ci < static_cast<std::ptrdiff_t>(n_chunks); ++ci) {
        const std::size_t c0 = static_cast<std::size_t>(ci) * kRefitChunk;
        const std::size_t c1 = std::min(n_root, c0 + kRefitChunk);
        std::int64_t lo = std::numeric_limits<std::int64_t>::max();
        std::int64_t hi = kNanProj;
        if (narrow) {
            // Branch-free form of the general loop below (k = 2 reuses column 0 with weight 0).
            const std::int16_t* x0 = codes + static_cast<std::size_t>(pick.num_indices[0]) * n_rows;
            const std::int16_t* x1 = codes + static_cast<std::size_t>(pick.num_indices[1]) * n_rows;
            const std::int16_t* x2 =
                (k == 3) ? codes + static_cast<std::size_t>(pick.num_indices[2]) * n_rows : x0;
            const std::int32_t w0 = pick.weights[0];
            const std::int32_t w1 = pick.weights[1];
            const std::int32_t w2 = (k == 3) ? pick.weights[2] : 0;
            std::int32_t lo32 = 0;
            std::int32_t hi32 = 0;
            project3_i32(x0, x1, x2, w0, w1, w2, c0, c1, projv32, lo32, hi32);
            if (hi32 != kNanProj32) {
                lo = lo32;
                hi = hi32;
            }
            cmin[ci] = lo;
            cmax[ci] = hi;
            continue;
        }
        for (std::size_t i = c0; i < c1; ++i) {
            const std::size_t r = is_contiguous ? i : rows[i];
            std::int64_t p = 0;
            bool missing = false;
            for (int q = 0; q < k; ++q) {
                const std::int16_t c =
                    codes[static_cast<std::size_t>(pick.num_indices[q]) * n_rows + r];
                if (c == kQ16SignedNanCode) {
                    missing = true;
                    break;
                }
                p += static_cast<std::int64_t>(pick.weights[q]) * static_cast<std::int64_t>(c);
            }
            if (missing) {
                projv[i] = kNanProj;
            } else {
                projv[i] = p;
                lo = std::min(lo, p);
                hi = std::max(hi, p);
            }
        }
        cmin[ci] = lo;
        cmax[ci] = hi;
    }
    std::int64_t pmin = std::numeric_limits<std::int64_t>::max();
    std::int64_t pmax = kNanProj;
    for (std::size_t ci = 0; ci < n_chunks; ++ci) {
        pmin = std::min(pmin, cmin[ci]);
        pmax = std::max(pmax, cmax[ci]);
    }
    if (pmax == kNanProj) {
        return best;
    }
    if (pmin >= pmax) {
        // One value among the rows that have one: missing rows can still be split from it, as the
        // full search does (E19b); without missing rows there is nothing to split.
        bool has_miss = false;
        for (std::size_t i = 0; i < n_root && !has_miss; ++i) {
            has_miss = narrow ? (projv32[i] == kNanProj32) : (projv[i] == kNanProj);
        }
        if (!has_miss) {
            return best;
        }
    }
    const std::int64_t range = pmax - pmin + 1;
    constexpr std::size_t kStride = static_cast<std::size_t>(kObliqueBins) + 1U;
    const std::size_t hist_size = n_leaves * kStride;
    sym.samp_hist.assign(n_chunks * hist_size, HistBin{});
    HistBin* chunk_hists = sym.samp_hist.data();
    // For k <= 3, |p| < 3 * 2^14 * 2^15, so (p - pmin) * kObliqueBins < 2^38 and range < 2^34: the
    // exact multiply-shift division applies (same quotient as oblique_bin_index, no hardware div).
    const bool fast_div = k <= 3;
    FastDiv64 div;
    div.prepare(static_cast<std::uint64_t>(range));
    // MITER_EXP_OBL_QBINS: the refit bins the chosen direction into the equal-count bins of all
    // the level's valid projections, as the full search does (oblique_equal_count_edges_unsorted on
    // the projections in row order, oblique_qbin_index64), and scans with those edges as
    // thresholds; before, the direction was picked with equal-count bins on the sample and refit
    // with equal-width bins.
    const bool qbins = sym.obl_qbins;
    std::int64_t qe[kObliqueBins] = {};
    if (qbins) {
        std::int64_t* vals = sym.qb_buf.data();
        std::size_t nv = 0U;
        for (std::size_t i = 0; i < n_root; ++i) {
            const std::int64_t p =
                narrow ? (projv32[i] == kNanProj32 ? kNanProj : projv32[i]) : projv[i];
            if (p != kNanProj) {
                vals[nv++] = p;
            }
        }
        oblique_equal_count_edges_unsorted(vals, vals + n_root, nv, pmin, pmax, pmax + 1, qe);
        qe[kObliqueBins - 1] = pmax + 1;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(n_threads) if (n_threads > 1 && n_chunks > 1U)
#endif
    for (std::ptrdiff_t ci = 0; ci < static_cast<std::ptrdiff_t>(n_chunks); ++ci) {
        const std::size_t c0 = static_cast<std::size_t>(ci) * kRefitChunk;
        const std::size_t c1 = std::min(n_root, c0 + kRefitChunk);
        HistBin* h = chunk_hists + static_cast<std::size_t>(ci) * hist_size;
        if (qbins) {
            for (std::size_t i = c0; i < c1; ++i) {
                const std::int64_t p =
                    narrow ? (projv32[i] == kNanProj32 ? kNanProj : projv32[i]) : projv[i];
                const std::uint8_t b =
                    (p == kNanProj) ? kMissingBinSentinel : oblique_qbin_index64(qe, p);
                HistBin& hb = h[static_cast<std::size_t>(leaf_ids[i]) * kStride + b];
                hb.g += static_cast<double>(g_seq[i]);
                hb.h += static_cast<double>(h_seq[i]);
                hb.c += 1;
            }
            continue;
        }
        if (narrow && fast_div) {
            // The same bins through pass 2's binning (32-bit multiply-shift division, NEON; the
            // missing sentinel is the same INT32_MIN and maps to the same bin kObliqueBins).
            ObliqueCandMeta cm;
            cm.k = static_cast<std::uint8_t>(k);
            cm.has_nan = 1U;
            ObliqueFastBin bdiv;
            bdiv.init(div);
            std::uint8_t bins[kObliqueMicroBlock];
            for (std::size_t mb0 = c0; mb0 < c1; mb0 += kObliqueMicroBlock) {
                const std::size_t len = std::min(kObliqueMicroBlock, c1 - mb0);
                sym_oblique_pass2_bins(nullptr, 0U, nullptr, true, mb0, len, cm,
                                       static_cast<std::int32_t>(pmin), bdiv, true, projv32, bins);
                for (std::size_t i = 0; i < len; ++i) {
                    const std::size_t t = mb0 + i;
                    HistBin& hb = h[static_cast<std::size_t>(leaf_ids[t]) * kStride + bins[i]];
                    hb.g += static_cast<double>(g_seq[t]);
                    hb.h += static_cast<double>(h_seq[t]);
                    hb.c += 1;
                }
            }
            continue;
        }
        for (std::size_t i = c0; i < c1; ++i) {
            const std::int64_t p =
                narrow ? (projv32[i] == kNanProj32 ? kNanProj : projv32[i]) : projv[i];
            std::size_t b = static_cast<std::size_t>(kObliqueBins);
            if (p != kNanProj) {
                b = fast_div ? static_cast<std::size_t>(
                                   div.div(static_cast<std::uint64_t>(p - pmin) *
                                           static_cast<std::uint64_t>(kObliqueBins)))
                             : oblique_bin_index(p, pmin, range);
            }
            HistBin& hb = h[static_cast<std::size_t>(leaf_ids[i]) * kStride + b];
            hb.g += static_cast<double>(g_seq[i]);
            hb.h += static_cast<double>(h_seq[i]);
            hb.c += 1;
        }
    }
    bool any_nan = false;
    HistBin* hist = chunk_hists; // chunk 0 accumulates the others, in chunk order
    for (std::size_t ci = 1; ci < n_chunks; ++ci) {
        const HistBin* h = chunk_hists + ci * hist_size;
        for (std::size_t j = 0; j < hist_size; ++j) {
            hist[j].g += h[j].g;
            hist[j].h += h[j].h;
            hist[j].c += h[j].c;
        }
    }
    for (std::size_t l = 0; l < n_leaves; ++l) {
        any_nan = any_nan || (hist[l * kStride + static_cast<std::size_t>(kObliqueBins)].c > 0);
    }
    double best_gain = -std::numeric_limits<double>::infinity();
    std::int64_t best_thr = 0;
    bool best_nan_left = true;
    bool found = false;
    scan_sym_oblique_hist(hist, n_leaves, leaf_g, leaf_h, leaf_c, parent_score, params.lambda_l2,
                          params.min_sum_hessian_in_leaf, params.min_data_in_leaf,
                          params.min_gain_to_split, pmin, range, any_nan, best_gain, best_thr,
                          best_nan_left, found, nullptr, nullptr, qbins ? qe : nullptr);
    if (!found) {
        return best;
    }
    best = pick;
    best.gain = best_gain;
    best.threshold = best_thr;
    best.nan_go_left = best_nan_left;
    best.valid = true;
    return best;
}

} // namespace miter::sym_detail
